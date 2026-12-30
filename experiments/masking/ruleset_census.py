#!/usr/bin/env python3
"""Read-only census of alert-silencing semantics in public rulesets.

Inputs (archives are read in memory, never extracted to disk):
  emerging.rules.tar.gz  Emerging Threats Open ruleset for Suricata
  wazuh.tar.gz           Wazuh source tarball (ruleset/rules/*.xml)
Usage: python3 -I ruleset_census.py emerging.rules.tar.gz wazuh.tar.gz
A rule is "enabled" when its line is not commented out. Writes census_summary.json.
"""
import sys, tarfile, re, json, hashlib, statistics, collections, datetime

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

def q(vals):
    if not vals:
        return None
    v = sorted(vals)
    return {"n": len(v), "min": v[0], "median": statistics.median(v), "max": v[-1]}

def parse_opts(s):
    d = {}
    for part in s.split(','):
        part = part.strip()
        if ' ' in part:
            k, v = part.split(None, 1)
            d[k.strip()] = v.strip()
    return d

def et_census(path):
    rule_re = re.compile(r'^\s*(#\s*)?(alert|drop|reject|pass)\s', re.I)
    thr_re = re.compile(r'\bthreshold\s*:\s*([^;]+);')
    df_re = re.compile(r'\bdetection_filter\s*:\s*([^;]+);')
    out = {}
    for state in ("enabled", "disabled"):
        out[state] = {"rules": 0, "threshold": 0, "detection_filter": 0,
                      "type": collections.Counter(), "track": collections.Counter(),
                      "limit_count1": 0, "limit_seconds": [], "both_seconds": []}
    files = 0
    with tarfile.open(path, 'r:gz') as tf:
        for m in tf:
            if not (m.isfile() and m.name.endswith('.rules')):
                continue
            files += 1
            text = tf.extractfile(m).read().decode('utf-8', 'replace')
            for line in text.splitlines():
                mm = rule_re.match(line)
                if not mm:
                    continue
                st = out["disabled" if mm.group(1) else "enabled"]
                st["rules"] += 1
                if df_re.search(line):
                    st["detection_filter"] += 1
                t = thr_re.search(line)
                if not t:
                    continue
                st["threshold"] += 1
                o = parse_opts(t.group(1))
                typ = o.get('type', '?')
                st["type"][typ] += 1
                st["track"][o.get('track', '?')] += 1
                try:
                    secs = int(o.get('seconds', ''))
                except ValueError:
                    secs = None
                if typ == 'limit':
                    if o.get('count') == '1':
                        st["limit_count1"] += 1
                    if secs is not None:
                        st["limit_seconds"].append(secs)
                if typ == 'both' and secs is not None:
                    st["both_seconds"].append(secs)
    for st in out.values():
        st["type"] = dict(st["type"]); st["track"] = dict(st["track"])
        st["limit_seconds"] = q(st["limit_seconds"]); st["both_seconds"] = q(st["both_seconds"])
    return {"rule_files": files, **out}

def wazuh_census(path):
    rule_tag = re.compile(r'<rule\b([^>]*)>', re.S)
    def attr(a, s):
        m = re.search(r'\b%s\s*=\s*"([^"]*)"' % a, s)
        return m.group(1) if m else None
    rules = ign = freq = files = 0
    ign_vals = []; ign_files = collections.Counter()
    with tarfile.open(path, 'r:gz') as tf:
        for m in tf:
            if not (m.isfile() and '/ruleset/rules/' in m.name and m.name.endswith('.xml')):
                continue
            files += 1
            text = tf.extractfile(m).read().decode('utf-8', 'replace')
            text = re.sub(r'<!--.*?-->', '', text, flags=re.S)  # drop commented-out rules
            for r in rule_tag.finditer(text):
                rules += 1
                a = r.group(1)
                if attr('frequency', a):
                    freq += 1
                v = attr('ignore', a)
                if v:
                    ign += 1; ign_files[m.name.rsplit('/', 1)[-1]] += 1
                    try:
                        ign_vals.append(int(v))
                    except ValueError:
                        pass
    return {"rule_files": files, "rules": rules, "with_ignore": ign, "with_frequency": freq,
            "ignore_seconds": q(ign_vals), "top_files_with_ignore": ign_files.most_common(5)}

def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emerging-rules", required=True,
                        help="Emerging Threats Open Suricata rules archive (.tar.gz)")
    parser.add_argument("--wazuh", required=True,
                        help="Wazuh source archive containing ruleset/rules/*.xml (.tar.gz)")
    parser.add_argument("--out", required=True, help="output JSON path")
    args = parser.parse_args()
    result = {"date": datetime.date.today().isoformat(),
              "et_file": args.emerging_rules, "et_sha256": sha(args.emerging_rules),
              "et": et_census(args.emerging_rules),
              "wazuh_file": args.wazuh, "wazuh_sha256": sha(args.wazuh),
              "wazuh": wazuh_census(args.wazuh)}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, default=str) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1, default=str))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
