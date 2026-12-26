# -*- coding: utf-8 -*-
import sys, json, time
sys.path.insert(0, r"C:\Users\tzh03\Downloads\复现结果\P1D_紧凑DSL分层规划\scripts")
import dsl_core as core
tasks = core.build_tasks(rebuild=True)
print("tasks:", len(tasks), {c: sum(1 for t in tasks if t['category']==c) for c in ['simple','medium','relative']})
okc=0; t0=time.time()
for t in tasks:
    steps=[]
    for g in t['goals']:
        arm = 'L' if g['object']=='yellow_block' else 'R'
        if g['kind']=='inside': tgt={'type':'container','container':g['container']}
        elif g['kind']=='absolute': tgt={'type':'absolute','xy_m':g['xy_m']}
        else: tgt={'type':'relative','ref':g['ref'],'dir':g['dir'],'off_cm':g['off_cm']}
        steps.append({'arm':arm,'object':g['object'],'target':tgt,'jaw':0.0})
    r=core.execute_semantic_steps(t,steps)
    okc+=int(r['success'])
    cs=[]
    for c in r['goal_checks']:
        if 'error_cm' in c: cs.append(f"{c['goal']['object'][:1]}:err={c['error_cm']}cm refshift={c.get('ref_shift_cm','-')} ok={c['achieved']}")
        else: cs.append(f"{c['goal']['object'][:1]}:{c['detail']} ok={c['achieved']}")
    print(f"{t['id']} {t['category']:8s} succ={r['success']} order={r['order_ok']} wall={r['exec_wall_s']}s sim={r['exec_sim_s']}s err={r['exec_error']} | "+' ; '.join(cs), flush=True)
print(f"ORACLE {okc}/{len(tasks)} in {time.time()-t0:.1f}s")
