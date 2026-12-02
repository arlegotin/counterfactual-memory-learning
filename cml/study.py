from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
import math
import platform
import resource
from time import perf_counter

import numpy as np
import torch

from .audit import audit_episode, compile_episode
from .baselines import Dictionary, dictionary_episode
from .records import append_rows, source_digest, write_json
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
    seconds = []
    for tape in tapes:
        if ledger:
            ledger.check()
        start = perf_counter()
        row = scorer(tape)
        seconds.append(perf_counter()-start)
        rows.append(dict(row,episode_id=tape.episode.episode_id,family=tape.episode.family,
                         query_count=row["query_count"],fold=fold,method=method,policy_mode=mode,
                         elapsed_seconds=seconds[-1]))
    return {"method":method,"fold":fold,"mode":mode,
            "nll":float(np.mean([_nll(row) for row in rows])),
            "accuracy":float(np.mean([r["correct_count"]/r["query_count"] for r in rows])),
            "acceptance":float(np.mean([r.get("write_strength_sum",r["accepted_writes"])/r["candidates"]
                                        for r in rows])),
            "fit_seconds":fit_seconds,"median_rollout_seconds":float(np.median(seconds)),
            "rollout_p25":float(np.quantile(seconds,.25)),"rollout_p75":float(np.quantile(seconds,.75)),
            "state_bytes":state_bytes},rows


class Ledger:
    def __init__(self,out,cap):
        self.out, self.cap = out,cap
        self.start = perf_counter()
        self.rows = []

    def check(self):
        if perf_counter()-self.start >= self.cap:
            raise BudgetExhausted("headroom wall-time cap reached")

    def record(self,phase,params,nll,seconds):
        row = dict(phase=phase,params=params,nll=nll,seconds=seconds)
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
            ledger.record(name,params,nll,(perf_counter()-start) if temperature==1 else 0.)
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
    null = [np.mean([np.logaddexp.reduce([2*a-1,1-2*a]) - [2*a-1,1-2*a][y]
                     for y in (0,1)]) for a in (0,1)]
    if not (row["correct_count"]==row["query_count"] and _nll(row)<_nll(zero)
            and abs(null[0]-null[1]) < 1e-12):
        raise AssertionError("positive or equal-information control failed")
    return {"clean_accuracy":1.,"never_write_nll":_nll(zero),"strict_null_losses":null}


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
    for method in set(row["method"] for row in rows)-{"restricted_ridge"}:
        comparisons = []
        for fold in ("a","b"):
            by_name = {r["method"]:r for r in rows if r["fold"]==fold}
            a,b = by_name[method],by_name["restricted_ridge"]
            comparisons.append(a["nll"] <= b["nll"] and a["fit_seconds"] <= b["fit_seconds"]
                               and a["rollout_p75"] <= b["rollout_p25"]
                               and a["state_bytes"] <= b["state_bytes"]
                               and (a["nll"] < b["nll"] or a["state_bytes"] < b["state_bytes"]))
        if all(comparisons):
            return method
    return None


def _summary(rows):
    lines = ["| Fold | Method | NLL (nats/query) | Accuracy | Fit seconds | Median rollout (ms) | State bytes |",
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
            start = perf_counter()
            ridges = [(penalty,_ridge(labels,penalty)) for penalty in (1e-4,1e-2,1.)]
            ridge_fit = (perf_counter()-start)/len(ridges)
            best = None
            for penalty,coef in ridges:
                start = perf_counter()
                nll = float(np.mean([_nll(predict_rollout(t,shared,_ridge_actions(t,coef)))
                                     for t in validation]))
                ledger.record("ridge_"+fold,{"penalty":penalty},nll,perf_counter()-start)
                if best is None or nll < best[0]:
                    best = (nll,coef,penalty)
            coef = best[1]
            random_rate = float(np.mean([np.mean(_ridge_actions(t,coef)[list(t.writes)])
                                         for t in validation]))
            run["diagnostics"]["ridge_"+fold] = {"penalty":best[2],"acceptance_match":random_rate}
            run["diagnostics"]["effects_"+fold] = _effect_summary(labels,profile["max_effect_error"])
            start = perf_counter()
            continuous = new_state(shared,replicate=0)
            curve = []
            # Fit to the same fold. Validation picks the checkpoint without seeing the test fold.
            best_state,best_nll,fit_time = None,float("inf"),0.
            for epoch in range(4):
                epoch_start = perf_counter()
                for offset in range(0,len(train),cfg.B):
                    ledger.check()
                    fit_batch(continuous,train[offset:offset+cfg.B],shared,
                              method="continuous_bptt",microbatch=min(8,cfg.B))
                fit_time += perf_counter()-epoch_start
                value = float(np.mean([_nll(score_episode(continuous,t,method="continuous_bptt",
                                         mode="fractional",uniforms=None)) for t in validation]))
                curve.append(value)
                if value < best_nll:
                    best_nll = value
                    best_state = {k:v.detach().clone() for k,v in continuous.gate.state_dict().items()}
            ledger.record("continuous_"+fold,{"epochs":4,"curve":curve},best_nll,perf_counter()-start)
            continuous.gate.load_state_dict(best_state)
            choices = [
                ("fixed_p05",lambda t: predict_rollout(t,shared,reference_actions(reference,t,"evaluation")<.5),
                 "stochastic",0.,state_bytes),
                ("random_matched",lambda t:predict_rollout(t,shared,reference_actions(reference,t,"evaluation")<random_rate),
                 "stochastic",0.,state_bytes),
                ("never_write",lambda t:predict_rollout(t,shared,np.zeros(len(t.labels))),"fixed",0.,state_bytes),
                ("all_write",lambda t:predict_rollout(t,all_write,np.ones(len(t.labels))),"fixed",0.,state_bytes),
                ("heuristic",lambda t:predict_rollout(t,shared,_cue(t,cue)),"deterministic",0.,state_bytes),
                ("restricted_ridge",lambda t:predict_rollout(t,shared,_ridge_actions(t,coef)),
                 "deterministic",fit+ridge_fit,state_bytes),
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
        run["outcome"]=spending_decision(gains,dominated=bool(dominant),complete=True,audit_question=audit_question)
        run["status"]="complete"
        run["gains"],run["dominant"]=gains,dominant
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
    run["tuning_seconds"]=sum(r["seconds"] for r in ledger.rows)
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
            f"Logged grid search {run['tuning_seconds']:.2f} s.", ""]
    if "gains" in run:
        result.append("Paired held-out fold NLL reductions versus the half-write reference were "
                      +", ".join(f"{x:+.5f}" for x in run["gains"])+" nats/query.")
    if run.get("dominant"):
        result.append(f"The {run['dominant']} comparator dominated restricted ridge on both folds.")
    if run.get("reason"):
        result.append(run["reason"])
    if run.get("audit_profile"):
        p=run["audit_profile"]
        result.append(f"Maximum dense/compact signed-effect discrepancy {p['max_effect_error']:.3g}.")
        for engine in ("dense","trace"):
            result.append(f"- {engine} median {np.median(p['seconds'][engine])*1000:.2f} ms "
                          f"and {p['state_bytes'][engine]:,} bytes of alternative state.")
    result += ["",*_summary(run["rows"]), "",
               "Fold differences are descriptive development evidence across two codebook families."]
    return result
