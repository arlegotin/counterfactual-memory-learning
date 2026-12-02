from dataclasses import asdict, replace
import hashlib
from itertools import product
import json
from pathlib import Path
import math
import platform
import resource
from time import perf_counter

import numpy as np
import torch

from .audit import audit_episode, compile_episode, numpy_oracle
from .baselines import Dictionary, dictionary_episode
from .records import _save_audits, append_rows, source_digest, write_json
from .stream import demonstration, make_episode
from .train import (collect_records, fit_batch, new_state, predict_rollout, reference_actions,
                    score_episode)


class BudgetExhausted(Exception):
    pass


def spending_decision(gains, *, dominated, complete, audit_question):
    if not complete or len(gains) != 2:
        return "inconclusive"
    if all(gain > 0 for gain in gains) and not dominated:
        return "learning_pilot"
    return "auditor_only" if audit_question else "stop"


def _bank(cfg, name, size, split="development", condition="iid"):
    return [compile_episode(make_episode(cfg,split=split,replicate=0,bank=name,episode_id=i,
                                        condition=condition),cfg) for i in range(size)]


def _nll(row):
    return row["loss_sum_nats"] / row["query_count"]


def _evaluate(tapes, method, scorer, *, fold, mode, fit_seconds, state_bytes, ledger=None):
    rows = []
    for tape in tapes:
        if ledger:
            ledger.check()
        start = perf_counter()
        row = scorer(tape)
        rows.append(dict(row,episode_id=tape.episode.episode_id,family=tape.episode.family,
                         fold=fold,method=method,policy_mode=mode,
                         elapsed_seconds=perf_counter()-start))
    return summarize_episodes(rows, method=method, fold=fold, mode=mode,
                              fit_seconds=fit_seconds, state_bytes=state_bytes),rows


def summarize_episodes(rows, *, method, fold, mode, fit_seconds, state_bytes):
    seconds = [row["elapsed_seconds"] for row in rows]
    return {"method":method,"fold":fold,"mode":mode,
            "nll":float(np.mean([_nll(row) for row in rows])),
            "accuracy":float(np.mean([r["correct_count"]/r["query_count"] for r in rows])),
            "acceptance":float(np.mean([r.get("write_strength_sum",r["accepted_writes"])/r["candidates"]
                                        for r in rows])),
            "fit_seconds":fit_seconds,"median_rollout_seconds":float(np.median(seconds)),
            "rollout_p25":float(np.quantile(seconds,.25)),"rollout_p75":float(np.quantile(seconds,.75)),
            "state_bytes":state_bytes}


class Ledger:
    def __init__(self,out,cap):
        self.out, self.cap = out,cap
        self.start = perf_counter()
        self.rows = []

    def check(self):
        if perf_counter()-self.start >= self.cap:
            raise BudgetExhausted("headroom wall-time cap reached")

    def record(self,phase,params,nll,seconds,*,fitting_seconds=0.):
        row = dict(phase=phase,params=params,nll=nll,seconds=seconds,
                   fitting_seconds=fitting_seconds)
        append_rows(self.out/"tuning.jsonl",[row])
        self.rows.append(row)


def _cached_reads(tape,cfg,actions):
    matrix = np.zeros((cfg.dv,cfg.dk),dtype=np.float32)
    rows,labels = [],[]
    for key,value,a,y in zip(tape.keys.numpy(),tape.values.numpy(),actions,tape.labels):
        if y >= 0:
            rows.append((matrix@key)[:cfg.C])
            labels.append(y)
        matrix *= cfg.lam
        if y < 0 and a:
            matrix += cfg.beta*np.outer(value-matrix@key,key)
    return np.stack(rows),np.array(labels)


def _calibrate(cfg,validation,ledger, *, probability, name):
    state = new_state(cfg,replicate=0)
    controls = [reference_actions(state,t,"calibration_actions") < probability for t in validation]
    decays = (2**(-1/32),2**(-1/128),2**(-1/512),1.,cfg.lam)
    best = None
    for beta,lam in product((.1,.5,1.),tuple(dict.fromkeys(decays))):
        ledger.check()
        start = perf_counter()
        candidate = replace(cfg,beta=beta,lam=lam)
        cached = [_cached_reads(t,candidate,a) for t,a in zip(validation,controls)]
        for temperature in (1.,4.,16.):
            losses = []
            for logits,labels in cached:
                scaled = temperature*logits
                losses.append(float(np.mean(np.logaddexp.reduce(scaled,axis=-1) -
                                            scaled[np.arange(len(labels)),labels])))
            nll = float(np.mean(losses))
            params = {"beta":beta,"lam":lam,"temperature":temperature}
            ledger.record(name,params,nll,perf_counter()-start)
            start = perf_counter()
            if best is None or nll < best[0]:
                best = (nll,replace(candidate,temperature=temperature))
    return best[1]


def _pick(validation, grid, scorer, ledger, name):
    best = None
    for params in grid:
        ledger.check()
        start = perf_counter()
        values = [_nll(scorer(t,params)) for t in validation]
        value = float(np.mean(values))
        ledger.record(name,params,value,perf_counter()-start)
        if best is None or value < best[0]:
            best = value,params
    return best[1]


def _cue(tape,params):
    h = tape.features.numpy()
    source,relevance,count,age,_ = h[:,-5:].T
    return source*params[0] + relevance*params[1] + count*params[2] + age*params[3] >= params[4]


def _ridge(records,ridge):
    x = np.stack([r.h.numpy() for r in records]).astype(np.float64)
    x = np.column_stack((x,np.ones(len(x))))
    values = np.asarray([r.effect for r in records])
    weights = np.asarray([1/r.pi for r in records])
    penalty = np.eye(x.shape[1])*ridge
    penalty[-1,-1] = 0
    return np.linalg.solve(x.T@(x*weights[:,None])+penalty,x.T@(weights*values))


def _ridge_actions(tape,coef):
    return tape.features.numpy()@coef[:-1]+coef[-1] > 0


def _controls(cfg):
    clean_cfg = replace(cfg,lam=1.,beta=1.)
    clean = compile_episode(demonstration(clean_cfg,"clean"),clean_cfg)
    row = predict_rollout(clean,clean_cfg,np.ones(len(clean.labels)))
    zero = predict_rollout(clean,clean_cfg,np.zeros(len(clean.labels)))
    if row != predict_rollout(clean,clean_cfg,np.ones(len(clean.labels))):
        raise AssertionError("identical-method A/A control failed")
    actions = np.random.default_rng(42).integers(0,2,size=len(clean.labels))
    exact = [numpy_oracle(clean.episode,clean_cfg,actions,t) for t in clean.writes]
    trace = audit_episode(clean,actions,list(clean.writes),pi=1.,cfg=clean_cfg,
                          engine="trace",target_kind="episode_Q",snapshot_id=0)
    max_error = max(abs(a.effect-b) for a,b in zip(trace,exact))
    null = [np.mean([np.logaddexp.reduce([2*a-1,1-2*a]) - [2*a-1,1-2*a][y]
                     for y in (0,1)]) for a in (0,1)]
    if not (row["correct_count"]==row["query_count"] and _nll(row)<_nll(zero)
            and abs(null[0]-null[1]) < 1e-12 and max_error <= 1e-4):
        raise AssertionError("positive or equal-information control failed")
    return {"clean_accuracy":1.,"never_write_nll":_nll(zero),"strict_null_losses":null,
            "aa_difference":0.,"short_dense_all_anchors":len(exact),
            "short_dense_max_effect_error":max_error}


def _audit_rows(cfg,tape,ledger, *, repeats=3):
    uniforms = reference_actions(new_state(cfg,replicate=0),tape,"audit_cost_actions")
    actions = uniforms < .5
    anchors = sorted(np.random.default_rng(42).choice(tape.writes,cfg.K,replace=False).tolist())
    outputs = {}
    timings = {"dense":[],"trace":[]}
    def run(engine):
        return audit_episode(tape,actions,anchors,pi=cfg.K/len(tape.writes),cfg=cfg,
                             engine=engine,target_kind="episode_Q",snapshot_id=0)
    for engine in ("dense","trace"):
        outputs[engine] = run(engine)
    for block in range(repeats):
        order = ("dense","trace") if block%2 else ("trace","dense")
        for engine in order:
            ledger.check()
            start = perf_counter()
            run(engine)
            timings[engine].append(perf_counter()-start)
    max_error = max(abs(a.effect-b.effect) for a,b in zip(outputs["dense"],outputs["trace"]))
    if max_error > 1e-4:
        raise AssertionError("anchor-scale dense/compact audit mismatch")
    return {"seconds":timings,"max_effect_error":max_error,
            "state_bytes":{"dense":4*cfg.K*cfg.dv*cfg.dk,"trace":4*cfg.K*(cfg.dk+cfg.C)}}


def _dominates(rows):
    results = []
    for method in sorted({row["method"] for row in rows}-{"restricted_ridge"}):
        comparisons = []
        for fold in ("a","b"):
            by_name = {r["method"]:r for r in rows if r["fold"]==fold}
            a,b = by_name[method],by_name["restricted_ridge"]
            comparisons.append(a["nll"] <= b["nll"] and a["fit_seconds"] <= b["fit_seconds"]
                               and a["rollout_p75"] <= b["rollout_p25"]
                               and a["state_bytes"] <= b["state_bytes"]
                               and (a["nll"] < b["nll"] or a["state_bytes"] < b["state_bytes"]))
        if all(comparisons):
            results.append(method)
    return results


def _fit_continuous(cfg, train, validation, ledger, fold):
    """Select a complete-episode learner on the validation bank."""
    best_loss, best_state, best_fit = float("inf"), None, 0.
    curves = {}
    for rate in (1e-4,3e-4,1e-3,3e-3):
        state = new_state(replace(cfg,learning_rate=rate),replicate=0)
        history = {}
        fit_seconds = 0.
        interval_fit = 0.
        for epoch in range(1,13):
            start = perf_counter()
            for offset in range(0,len(train),cfg.B):
                ledger.check()
                fit_batch(state,train[offset:offset+cfg.B],cfg,
                          method="continuous_bptt",microbatch=min(8,cfg.B))
            epoch_fit = perf_counter()-start
            fit_seconds += epoch_fit
            interval_fit += epoch_fit
            if epoch % 2:
                continue
            validation_start = perf_counter()
            value = float(np.mean([_nll(score_episode(state,t,method="continuous_bptt",
                                          mode="fractional",uniforms=None)) for t in validation]))
            history[epoch] = value
            ledger.record("continuous_"+fold,{"epoch":epoch,"learning_rate":rate},
                          value,interval_fit+perf_counter()-validation_start,
                          fitting_seconds=interval_fit)
            interval_fit = 0.
            if value < best_loss:
                best_loss,best_fit = value,fit_seconds
                best_state = {k:v.detach().clone() for k,v in state.gate.state_dict().items()}
                best_rate,best_epoch = rate,epoch
        curves[str(rate)] = list(history.values())
    winner = curves[str(best_rate)]
    plateau = max(winner[-3:])-min(winner[-3:]) < 1e-4
    state = new_state(replace(cfg,learning_rate=best_rate),replicate=0)
    state.gate.load_state_dict(best_state)
    return state,best_fit,{"learning_rate":best_rate,"epoch":best_epoch,
                           "curves":curves,"plateau":plateau}


def _summary(rows):
    lines = ["| Fold | Method | NLL (nats/query) | Accuracy | Fit seconds | Compiled rollout median (ms) | State bytes |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for row in sorted(rows,key=lambda x:(x["fold"],x["nll"])):
        lines.append("| {fold} | {method} | {nll:.5f} | {accuracy:.1%} | {fit_seconds:.3f} | "
                     "{latency:.2f} | {state_bytes} |".format(
                         **row,latency=row["median_rollout_seconds"]*1000))
    return lines


def run_headroom(cfg,out_dir,cap_seconds=7200, *, bank_size=32):
    if not math.isfinite(cap_seconds) or cap_seconds <= 0 or bank_size < 2:
        raise ValueError("finite positive cap and at least two episodes per bank required")
    out = Path(out_dir)
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    ledger = Ledger(out,cap_seconds)
    run = {"type":"headroom","title":"# Fixed-representation headroom on CPU",
           "status":"running","schema_version":1,
           "config":asdict(cfg),"source":source_digest(),"bank_size":bank_size,
           "threads":torch.get_num_threads(),"platform":platform.platform(),"rows":[],
           "summary":[],"cap_seconds":cap_seconds,"diagnostics":{}}
    write_json(out/"run.json",run)
    rows, gains = run["rows"], []
    state_bytes = 4*cfg.dk*cfg.dv + 8*cfg.Nkeys
    calibration = {}
    try:
        run["diagnostics"].update(_controls(cfg))
        fold_a,fold_b = _bank(cfg,"fold_a",bank_size),_bank(cfg,"fold_b",bank_size)
        validation = _bank(cfg,"tuning",bank_size,split="validation")
        reference = new_state(cfg,replicate=0)
        families = {t[0].episode.family for t in (fold_a,fold_b,validation)}
        if len(families) != 3:
            raise AssertionError("held-out codebooks overlap")
        run["banks"] = {name:[t.episode.digest for t in tapes] for name,tapes in
                        (("fold_a",fold_a),("fold_b",fold_b),("validation",validation))}
        shared = _calibrate(cfg,validation,ledger,probability=.5,name="matched_matrix")
        all_write = _calibrate(cfg,validation,ledger,probability=1.,name="all_write")
        calibration.update({"shared":asdict(shared),"all_write":asdict(all_write)})
        profile = _audit_rows(shared,fold_a[0],ledger)
        run["audit_profile"] = profile

        cue_grid = [(1.,0.,0.,0.,1.),(0.,1.,0.,0.,1.),(0.,0.,1.,0.,.1),
                    (0.,0.,0.,1.,.1),(1.,1.,0.,0.,1.),(1.,1.,0.,0.,2.),
                    (1.,.4,.15,.1,1.05),(.5,.8,.25,-.2,.65)]
        cue = _pick(validation,cue_grid,lambda t,p:predict_rollout(t,shared,_cue(t,p)),ledger,"cue")
        reliability = _bank(cfg,"reliability",min(8,bank_size),condition="reliability")
        run["diagnostics"]["reliability"] = {
            "cue":float(np.mean([_nll(predict_rollout(t,shared,_cue(t,cue))) for t in reliability])),
            "all":float(np.mean([_nll(predict_rollout(t,all_write,np.ones(len(t.labels))))
                                 for t in reliability]))}
        for kind in ("last","counts"):
            smooth = (.002,.006,.014,.026) if kind=="last" else (.005,.02,.08,.2)
            grid = [dict(smoothing=s,decay=d,admission=a,weight=w)
                    for s,d,a,w in product(smooth,(1.,) if kind=="last" else (.55,.85,1.),
                                           ("all","source"),(1.,) if kind=="last" else (1.,3.))]
            calibration[kind] = _pick(validation,grid,
                lambda t,p:dictionary_episode(t,cfg,kind,p,state_bytes),ledger,f"dict_{kind}")
        calibration["cue"] = cue
        run["calibration"] = calibration

        for fold,train,test in (("a",fold_b,fold_a),("b",fold_a,fold_b)):
            ledger.check()
            start = perf_counter()
            labels = []
            for tape in train:
                ledger.check()
                labels.extend(collect_records(reference,[tape],shared,engine="trace",
                                              method="trace_pg",reference=True))
            fit = perf_counter()-start
            _save_audits(out/f"ridge-training-{fold}.npz",labels)
            best = None
            for penalty in (1e-4,1e-2,1.,10.,100.):
                ledger.check()
                start = perf_counter()
                coef = _ridge(labels,penalty)
                ridge_fit = perf_counter()-start
                nll = float(np.mean([_nll(predict_rollout(t,shared,_ridge_actions(t,coef)))
                                     for t in validation]))
                ledger.record("ridge_"+fold,{"penalty":penalty},nll,perf_counter()-start,
                              fitting_seconds=ridge_fit)
                if best is None or nll < best[0]:
                    best = (nll,coef,penalty,ridge_fit)
            coef = best[1]
            random_rate = float(np.mean([np.mean(_ridge_actions(t,coef)[list(t.writes)])
                                         for t in validation]))
            run["diagnostics"]["ridge_"+fold] = {"penalty":best[2],"acceptance_match":random_rate}
            run["diagnostics"]["effects_"+fold] = _effect_summary(labels,profile["max_effect_error"])
            continuous,fit_time,fit_diagnostics = _fit_continuous(shared,train,validation,ledger,fold)
            run["diagnostics"]["continuous_"+fold] = fit_diagnostics
            choices = [
                ("fixed_p05",lambda t: predict_rollout(t,shared,reference_actions(reference,t,"evaluation")<.5),
                 "stochastic",0.,state_bytes),
                ("random_matched",lambda t:predict_rollout(t,shared,reference_actions(reference,t,"evaluation")<random_rate),
                 "stochastic",0.,state_bytes),
                ("never_write",lambda t:predict_rollout(t,shared,np.zeros(len(t.labels))),"fixed",0.,state_bytes),
                ("all_write",lambda t:predict_rollout(t,all_write,np.ones(len(t.labels))),"fixed",0.,state_bytes),
                ("heuristic",lambda t:predict_rollout(t,shared,_cue(t,cue)),"deterministic",0.,state_bytes),
                ("restricted_ridge",lambda t:predict_rollout(t,shared,_ridge_actions(t,coef)),
                 "deterministic",fit+best[3],state_bytes),
                ("continuous_bptt",lambda t:score_episode(continuous,t,method="continuous_bptt",
                 mode="fractional",uniforms=None),"fractional",fit_time,state_bytes),
            ]
            for name,scorer,mode,seconds,nbytes in choices:
                row,episode_rows = _evaluate(test,name,scorer,fold=fold,mode=mode,fit_seconds=seconds,
                                              state_bytes=nbytes,ledger=ledger)
                rows.append(row)
                append_rows(out/"episodes.jsonl",episode_rows)
            for kind in ("last","counts"):
                params=calibration[kind]
                nbytes=Dictionary(cfg,kind,budget=state_bytes,**params).nbytes
                row,episode_rows=_evaluate(test,"dict_"+kind,
                     lambda t:dictionary_episode(t,cfg,kind,params,state_bytes),fold=fold,mode="deterministic",
                     fit_seconds=0.,state_bytes=nbytes,ledger=ledger)
                rows.append(row)
                append_rows(out/"episodes.jsonl",episode_rows)
            by_name={r["method"]:r["nll"] for r in rows if r["fold"]==fold}
            gains.append(by_name["fixed_p05"]-by_name["restricted_ridge"])
        dominant = _dominates(rows)
        deadline = run["audit_profile"]["seconds"]
        audit_question = max(deadline["trace"]) >= min(deadline["dense"]) and min(deadline["trace"]) <= max(deadline["dense"])
        plateau = all(run["diagnostics"]["continuous_"+fold]["plateau"] for fold in ("a","b"))
        eligible = plateau or not all(gain > 0 for gain in gains)
        # A nonconverged comparator cannot justify going forward. A failed
        # independent headroom prerequisite still supplies a stopping decision.
        run["outcome"]=spending_decision(gains,dominated=bool(dominant),complete=eligible,
                                         audit_question=audit_question)
        run["status"]="complete"
        run["gains"],run["dominant"]=gains,dominant
        run["comparison_bounded"]=not plateau
        run["diagnostics"]["query_schedule"] = _schedule_summary(fold_a+fold_b)
    except BudgetExhausted as error:
        run.update(status="resource_limited",outcome="inconclusive",reason=str(error))
    except (Exception, KeyboardInterrupt) as error:
        run.update(status="failed",outcome="inconclusive",reason=str(error))
        write_json(out/"run.json",run)
        raise
    run["elapsed_seconds"]=perf_counter()-ledger.start
    run["process_peak_rss_bytes"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if platform.system()=="Darwin" else 1024)
    run["tuning_trial_seconds"]=sum(r["seconds"] for r in ledger.rows)
    run["trial_fit_seconds"]=sum(r["fitting_seconds"] for r in ledger.rows)
    if (out/"episodes.jsonl").is_file():
        run["episodes_sha256"] = hashlib.sha256((out/"episodes.jsonl").read_bytes()).hexdigest()
    run["summary"]=_narrative(run)
    write_json(out/"run.json",run)
    return run


def _effect_summary(records, discrepancy):
    effect=np.array([r.effect for r in records])
    weight=np.array([1/r.pi for r in records])
    near=max(1e-12,5*discrepancy)
    by_action={}
    for action in (0,1):
        chosen=np.array([r.action==action for r in records])
        if chosen.any():
            subset=effect[chosen]
            by_action[str(action)]={name:float(np.average(mask,weights=weight[chosen])) for name,mask in
                 (("positive",subset>near),("negative",subset<-near),("near_zero",np.abs(subset)<=near))}
    total=sum(r.total_abs/r.pi for r in records)
    return {"anchors":len(records),"near_zero_threshold":near,"by_action":by_action,
            "weighted_oracle_regret":float(np.average(
              [max(r.effect,0)-r.action*r.effect for r in records],weights=weight)),
            "absolute_mass_after_64":sum(r.late_abs/r.pi for r in records)/total if total else 0,
            "signed_loss_after_64":float(np.average([r.late_sum/r.denominator for r in records],weights=weight))}


def _schedule_summary(tapes):
    tickets,requested,realized,queries=0,[],[],0
    for tape in tapes:
        for index,item in tape.episode.private.items():
            if "requested_delay" in item:
                requested.append(item["requested_delay"])
            if "ticket_origin" in item:
                queries+=1
                if item["ticket_origin"] is not None:
                    tickets+=1
                    realized.append(index-item["ticket_origin"])
    return {"fallback_fraction":1-tickets/queries,
            "requested_delay_median":float(np.median(requested)) if requested else None,
            "served_ticket_age_median":float(np.median(realized)) if realized else None}


def _narrative(run):
    result=[f"Development decision **{run['outcome']}**.", "",
            f"Elapsed {run['elapsed_seconds']:.2f} s including search and evaluation.",
            f"Logged validation-search trials {run['tuning_trial_seconds']:.2f} s "
            f"including {run['trial_fit_seconds']:.2f} s of candidate fitting.", ""]
    if "gains" in run:
        result.append("Paired held-out fold NLL reductions versus the half-write reference were "
                      +", ".join(f"{x:+.5f}" for x in run["gains"])+" nats/query.")
        values = {(r["fold"],r["method"]):r["nll"] for r in run["rows"]}
        differences = [values[fold,"heuristic"]-values[fold,"restricted_ridge"] for fold in ("a","b")]
        result.append("The same reductions versus the cue rule were "
                      +", ".join(f"{x:+.5f}" for x in differences)+" nats/query.")
    if run.get("dominant"):
        names=", ".join(run["dominant"]) if isinstance(run["dominant"],list) else run["dominant"]
        result.append(f"The following comparators had lower loss and matched or improved the recorded "
                      f"fit time, cached-tape rollout time and array state on both folds — {names}.")
    if run.get("comparison_bounded"):
        result.append("Continuous BPTT remained bounded by the development training schedule.")
    if run.get("reason"):
        result.append(run["reason"])
    if run.get("audit_profile"):
        p=run["audit_profile"]
        result.append(f"Maximum dense/compact signed-effect discrepancy {p['max_effect_error']:.3g}.")
        for engine in ("dense","trace"):
            result.append(f"- {engine} median {np.median(p['seconds'][engine])*1000:.2f} ms "
                          f"and {p['state_bytes'][engine]:,} bytes of alternative state.")
    result += ["",*_summary(run["rows"]), "",
               "Fold differences are descriptive development evidence across two codebook families.",
               "Rollout timings use compiled tapes and include evaluator bookkeeping. "
               "They do not estimate live online latency."]
    return result


def regenerate_headroom(input_dir, run):
    observed = {}
    path = input_dir/"episodes.jsonl"
    if path.is_file():
        if "episodes_sha256" in run and hashlib.sha256(path.read_bytes()).hexdigest() != run["episodes_sha256"]:
            raise ValueError("episode ledger hash mismatch")
        with path.open() as handle:
            for text in handle:
                row = json.loads(text)
                key = (row["fold"],row["method"])
                observed.setdefault(key,[]).append(row)
    if run["status"] == "complete" and not observed:
        raise ValueError("complete headroom run is missing its episode ledger")
    rows = []
    for row in run["rows"]:
        key = (row["fold"],row["method"])
        raw = observed.pop(key,[])
        ids = sorted(r["episode_id"] for r in raw)
        if ids != list(range(run["bank_size"])) or len({r["family"] for r in raw}) != 1:
            raise ValueError(f"incomplete or inconsistent episode ledger for {key}")
        if any(r["query_count"] != (run["config"]["T"]-32)//4 for r in raw):
            raise ValueError(f"unexpected episode query count for {key}")
        metadata = {k:row[k] for k in ("method","fold","mode","fit_seconds","state_bytes")}
        rows.append(summarize_episodes(raw,**metadata))
    if observed and run["status"] == "complete":
        raise ValueError("unexpected method/fold in episode ledger")
    run = dict(run,rows=rows)
    if run["status"] == "complete":
        values = {(r["fold"],r["method"]):r["nll"] for r in rows}
        run["gains"] = [values[fold,"fixed_p05"]-values[fold,"restricted_ridge"]
                        for fold in ("a","b")]
        run["dominant"] = _dominates(rows)
    tuning_path = input_dir/"tuning.jsonl"
    if tuning_path.is_file():
        tuning = [json.loads(line) for line in tuning_path.read_text().splitlines()]
        run["tuning_trial_seconds"] = sum(row["seconds"] for row in tuning)
        run["trial_fit_seconds"] = sum(row.get("fitting_seconds",0.) for row in tuning)
    run["summary"] = _narrative(run)
    return run
