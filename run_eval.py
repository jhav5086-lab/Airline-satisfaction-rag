"""Eval runner for the chat.   python run_eval.py [--offline] [--only ID] [-v]

 Full mode  : needs GROQ_API_KEY (env or .streamlit/secrets.toml). Runs every check.
 --offline  : no LLM, no cost. Evaluates turns the app answers locally (small talk, refusal gate,
              "why" handling) and the LLM-free checks everywhere (retrieves, figs_include,
              charts_min, no_sources). LLM-dependent checks are reported as SKIP.

Checks: contains_all · contains_any · not_contains · exact · starts_with · max_chars · cites
        no_warning · no_sources · charts_min · figs_include · retrieves
Text checks ignore case and thousands separators (699,635 == 699635).
"""
import argparse, json, re, sys
import analysis as A, chat as C

OFFLINE_OK = {"retrieves", "figs_include", "charts_min", "no_sources"}


def norm(t): return re.sub(r"(?<=\d),(?=\d{3})", "", t).lower()


def run_check(name, arg, res):
    t, tl = res["text"], norm(res["text"])
    if name == "contains_all":  return [a for a in arg if norm(a) not in tl] or None
    if name == "contains_any":  return None if any(norm(a) in tl for a in arg) else f"none of {arg}"
    if name == "not_contains":  return [a for a in arg if norm(a) in tl] or None
    if name == "exact":         return None if t.strip() == arg else f"got {t[:80]!r}"
    if name == "starts_with":   return None if tl.strip().startswith(norm(arg)) else f"starts {t[:60]!r}"
    if name == "max_chars":     return None if len(t) <= arg else f"{len(t)} chars"
    if name == "cites":         return None if re.search(r"\[[^\]]{3,}\]", t) else "no [citation]"
    if name == "no_warning":    return None if "⚠️" not in t else "warning present"
    if name == "no_sources":    return None if not res["sources"] else f"{len(res['sources'])} sources"
    if name == "charts_min":    return None if len(res["figs"]) >= arg else f"{len(res['figs'])} charts"
    if name == "figs_include":  return [f for f in arg if f not in res["figs"]] or None
    if name == "retrieves":
        titles = " | ".join(s["title"] for s in res["sources"]).lower()
        return [a for a in arg if a.lower() not in titles] or None
    return f"unknown check {name}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true"); ap.add_argument("--only"); ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    art = A.load_artifacts("artifacts")
    ret = C.Retriever(C.build_chunks(art))
    client = model = None
    if not a.offline:
        client, model, note = C.get_client_and_model()
        if client is None:
            sys.exit(f"Full mode needs the LLM: {note}\nUse --offline for LLM-free checks.")
    sc = A.make_scorer(art, "A", "satisfied")
    ctx = {"thr": 0.5, "cost_fp": 1.0, "cost_fn": 1.0}
    live = C.live_state_text(ctx, sc, A.optimal_thresholds(sc, 1, 1))
    passed = failed = total_skip = 0
    for case in json.load(open("eval_cases.json")):
        if a.only and case["id"] != a.only:
            continue
        hist, problems, skip = [], [], 0
        for turn in case["turns"]:
            res = C.respond(turn["q"], hist, ret, live, client, model)
            for name, arg in turn["checks"].items():
                if a.offline and res["kind"] not in ("local", "refusal", "explanation") and name not in OFFLINE_OK:
                    skip += 1; continue
                err = run_check(name, arg, res)
                if err:
                    problems.append(f"turn {turn['q']!r}: {name} → {err}")
            if a.v:
                print(f"    [{res['kind']}] {turn['q']!r} → {res['text'][:110]!r} figs={res['figs']}")
            hist += [{"role": "user", "content": turn["q"]},
                     {"role": "assistant", "content": res["text"], "figs": res["figs"], "kind": res["kind"]}]
        total_skip += skip
        if problems:
            failed += 1; print(f"FAIL  {case['id']:32} {case['name']}"); [print("      -", p) for p in problems]
        else:
            passed += 1; print(f"PASS  {case['id']:32} {case['name']}" + (f"  ({skip} LLM checks skipped)" if skip else ""))
    print(f"\n{passed} passed · {failed} failed" + (f" · offline: {total_skip} LLM-dependent checks skipped — run without --offline to cover them" if a.offline else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
