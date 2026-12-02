"""Render README.md from README.template.md; every {{a.b.c|fmt}} is read from results/summary_metrics.json."""
import json, os, re
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    s = json.load(open(os.path.join(ROOT, "results", "summary_metrics.json")))
    tpl = open(os.path.join(ROOT, "README.template.md")).read()

    def sub(m):
        key, _, fmt = m.group(1).partition(":")
        v = s
        for k in key.split("."):
            v = v[int(k)] if isinstance(v, list) else v[k]
        return format(v, fmt or "") if fmt else str(v)
    out = re.sub(r"\{\{([^}]+)\}\}", sub, tpl)
    open(os.path.join(ROOT, "README.md"), "w").write(out)
    print("README.md rendered,", len(re.findall(r"\{\{", tpl)), "metric placeholders")


if __name__ == "__main__":
    main()
