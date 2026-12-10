import re
import json
import math
import requests
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_percentage_error

BASE_DIR = Path(".")
DATA_OUT = BASE_DIR / "public/data/skill_index.json"
JOBS_OUT = BASE_DIR / "public/data/live_jobs.json"
HIST_CSV = BASE_DIR / "data/daily_snapshots.csv"

DATA_OUT.parent.mkdir(parents=True, exist_ok=True)
HIST_CSV.parent.mkdir(parents=True, exist_ok=True)

SKILL_TAXONOMY = {
    "PyTorch": {"category": "AI/ML", "aliases": ["pytorch", "torch"], "auto_risk": 0.14, "base_salary_k": 148, "trend_slope": 0.042},
    "LLM / RAG": {"category": "AI/ML", "aliases": ["llm", "rag", "langchain", "llamaindex", "retrieval augmented", "generative ai", "genai"], "auto_risk": 0.12, "base_salary_k": 162, "trend_slope": 0.068},
    "AI Agents": {"category": "AI/ML", "aliases": ["ai agents", "agentic", "langgraph", "autogen", "crewai", "mcp"], "auto_risk": 0.10, "base_salary_k": 168, "trend_slope": 0.085},
    "MLOps": {"category": "AI/ML", "aliases": ["mlops", "mlflow", "kubeflow", "model deployment", "sagemaker", "vertex ai"], "auto_risk": 0.15, "base_salary_k": 152, "trend_slope": 0.052},
    "Scikit-learn": {"category": "AI/ML", "aliases": ["scikit-learn", "sklearn", "scikit learn"], "auto_risk": 0.28, "base_salary_k": 128, "trend_slope": 0.015},
    "Computer Vision": {"category": "AI/ML", "aliases": ["computer vision", "opencv", "yolo", "image segmentation"], "auto_risk": 0.18, "base_salary_k": 145, "trend_slope": 0.031},
    "NLP": {"category": "AI/ML", "aliases": ["nlp", "natural language processing", "transformers", "huggingface", "spacy"], "auto_risk": 0.19, "base_salary_k": 144, "trend_slope": 0.036},
    "TensorFlow": {"category": "AI/ML", "aliases": ["tensorflow", "keras"], "auto_risk": 0.24, "base_salary_k": 138, "trend_slope": -0.012},
    "Python": {"category": "Data", "aliases": ["python", "python3"], "auto_risk": 0.22, "base_salary_k": 132, "trend_slope": 0.025},
    "SQL": {"category": "Data", "aliases": ["sql", "postgresql", "postgres", "mysql", "bigquery", "snowflake sql"], "auto_risk": 0.32, "base_salary_k": 118, "trend_slope": 0.012},
    "Apache Spark": {"category": "Data", "aliases": ["spark", "pyspark", "apache spark", "databricks"], "auto_risk": 0.21, "base_salary_k": 142, "trend_slope": 0.028},
    "dbt": {"category": "Data", "aliases": ["dbt", "data build tool"], "auto_risk": 0.25, "base_salary_k": 134, "trend_slope": 0.034},
    "Apache Airflow": {"category": "Data", "aliases": ["airflow", "apache airflow", "orchestration"], "auto_risk": 0.24, "base_salary_k": 136, "trend_slope": 0.022},
    "Power BI / Tableau": {"category": "Data", "aliases": ["power bi", "powerbi", "tableau", "looker"], "auto_risk": 0.44, "base_salary_k": 102, "trend_slope": 0.004},
    "Excel / VBA": {"category": "Data", "aliases": ["excel", "vba", "spreadsheets"], "auto_risk": 0.68, "base_salary_k": 78, "trend_slope": -0.038},
    "Pandas / NumPy": {"category": "Data", "aliases": ["pandas", "numpy"], "auto_risk": 0.30, "base_salary_k": 122, "trend_slope": 0.014},
    "Docker": {"category": "Cloud/DevOps", "aliases": ["docker", "containers", "containerization"], "auto_risk": 0.20, "base_salary_k": 135, "trend_slope": 0.024},
    "Kubernetes": {"category": "Cloud/DevOps", "aliases": ["kubernetes", "k8s", "helm"], "auto_risk": 0.16, "base_salary_k": 150, "trend_slope": 0.038},
    "AWS": {"category": "Cloud/DevOps", "aliases": ["aws", "amazon web services", "ec2", "s3", "lambda"], "auto_risk": 0.19, "base_salary_k": 144, "trend_slope": 0.029},
    "GCP": {"category": "Cloud/DevOps", "aliases": ["gcp", "google cloud", "cloud run"], "auto_risk": 0.18, "base_salary_k": 146, "trend_slope": 0.035},
    "Terraform": {"category": "Cloud/DevOps", "aliases": ["terraform", "iac", "infrastructure as code"], "auto_risk": 0.21, "base_salary_k": 143, "trend_slope": 0.032},
    "CI/CD & GitHub Actions": {"category": "Cloud/DevOps", "aliases": ["ci/cd", "github actions", "jenkins", "gitlab ci"], "auto_risk": 0.26, "base_salary_k": 128, "trend_slope": 0.019},
    "FastAPI": {"category": "Backend", "aliases": ["fastapi"], "auto_risk": 0.25, "base_salary_k": 134, "trend_slope": 0.044},
    "Rust": {"category": "Backend", "aliases": ["rust", "rustlang"], "auto_risk": 0.12, "base_salary_k": 158, "trend_slope": 0.056},
    "Go (Golang)": {"category": "Backend", "aliases": ["golang", "go lang"], "auto_risk": 0.17, "base_salary_k": 149, "trend_slope": 0.037},
    "Node.js": {"category": "Backend", "aliases": ["node.js", "nodejs", "express.js"], "auto_risk": 0.36, "base_salary_k": 122, "trend_slope": 0.005},
    "Java / Spring": {"category": "Backend", "aliases": ["java", "spring boot", "springboot"], "auto_risk": 0.34, "base_salary_k": 129, "trend_slope": 0.002},
    "C++": {"category": "Backend", "aliases": ["c++", "cpp"], "auto_risk": 0.16, "base_salary_k": 146, "trend_slope": 0.018},
    "PHP / WordPress": {"category": "Backend", "aliases": ["php", "wordpress", "laravel"], "auto_risk": 0.64, "base_salary_k": 82, "trend_slope": -0.045},
    "TypeScript": {"category": "Frontend", "aliases": ["typescript", "ts"], "auto_risk": 0.31, "base_salary_k": 130, "trend_slope": 0.029},
    "React / Next.js": {"category": "Frontend", "aliases": ["react", "reactjs", "next.js", "nextjs"], "auto_risk": 0.38, "base_salary_k": 126, "trend_slope": 0.016},
    "HTML / CSS / jQuery": {"category": "Frontend", "aliases": ["jquery", "bootstrap", "html/css"], "auto_risk": 0.74, "base_salary_k": 72, "trend_slope": -0.058},
    "Cybersecurity / AppSec": {"category": "Security", "aliases": ["cybersecurity", "appsec", "devsecops", "penetration testing", "soc"], "auto_risk": 0.13, "base_salary_k": 152, "trend_slope": 0.049},
    "Manual QA Testing": {"category": "QA", "aliases": ["manual testing", "manual qa", "black box testing"], "auto_risk": 0.78, "base_salary_k": 66, "trend_slope": -0.062},
    "Automated Testing": {"category": "QA", "aliases": ["playwright", "cypress", "selenium", "pytest"], "auto_risk": 0.35, "base_salary_k": 115, "trend_slope": 0.018},
    "System Design": {"category": "Architecture", "aliases": ["system design", "distributed systems", "microservices", "kafka"], "auto_risk": 0.11, "base_salary_k": 160, "trend_slope": 0.041},
}

ROLE_PROFILES = {
    "Data Scientist": ["Python", "SQL", "Pandas / NumPy", "Scikit-learn", "PyTorch", "LLM / RAG", "NLP", "MLOps", "AWS", "Apache Spark"],
    "ML / AI Engineer": ["Python", "PyTorch", "LLM / RAG", "AI Agents", "MLOps", "FastAPI", "Docker", "Kubernetes", "AWS", "System Design"],
    "Data Engineer": ["Python", "SQL", "Apache Spark", "dbt", "Apache Airflow", "AWS", "GCP", "Docker", "Terraform", "System Design"],
    "Full-Stack / SDE": ["TypeScript", "React / Next.js", "Python", "FastAPI", "Node.js", "SQL", "Docker", "AWS", "CI/CD & GitHub Actions", "System Design"],
    "Backend / Systems Engineer": ["Go (Golang)", "Rust", "C++", "Python", "SQL", "Docker", "Kubernetes", "AWS", "System Design", "Cybersecurity / AppSec"],
}


def extract_skills(text: str) -> list:
    if not text:
        return []
    lower = " " + re.sub(r"[^a-z0-9+#/.\s-]", " ", text.lower()) + " "
    found = []
    for sk, meta in SKILL_TAXONOMY.items():
        for alias in meta["aliases"]:
            if re.search(r"(?<![a-z0-9])" + re.escape(alias.lower()) + r"(?![a-z0-9])", lower):
                found.append(sk)
                break
    return sorted(set(found))


def fetch_all_live_jobs():
    counts = {}
    salary_samples = {}
    live_jobs = []
    sources_active = []
    headers = {"User-Agent": "GlobalSkillShiftIndex/2.0 (Educational Data Science Project)"}

    # 1. Remotive Public API
    try:
        r = requests.get("https://remotive.com/api/remote-jobs?category=software-dev", headers=headers, timeout=15)
        if r.status_code == 200:
            jobs = r.json().get("jobs", [])[:150]
            if jobs:
                sources_active.append("Remotive")
            for j in jobs:
                txt = f"{j.get('title', '')} {' '.join(j.get('tags', []))} {j.get('description', '')}"
                sks = extract_skills(txt)
                for sk in sks:
                    counts[sk] = counts.get(sk, 0) + 1
                if sks and j.get("url"):
                    live_jobs.append({
                        "title": str(j.get("title", ""))[:90],
                        "company": str(j.get("company_name", "Global Tech"))[:50],
                        "location": str(j.get("candidate_required_location", "Remote / Global"))[:45],
                        "source": "Remotive",
                        "salary": str(j.get("salary", ""))[:35] or "Competitive",
                        "skills": sks[:8],
                        "url": j.get("url"),
                    })
    except Exception as e:
        print(f"Remotive skipped: {e}")

    # 2. Arbeitnow Public API
    try:
        r = requests.get("https://www.arbeitnow.com/api/job-board-api", headers=headers, timeout=15)
        if r.status_code == 200:
            jobs = r.json().get("data", [])[:150]
            if jobs:
                sources_active.append("Arbeitnow")
            for j in jobs:
                txt = f"{j.get('title', '')} {' '.join(j.get('tags', []))} {j.get('description', '')}"
                sks = extract_skills(txt)
                for sk in sks:
                    counts[sk] = counts.get(sk, 0) + 1
                if sks and j.get("url"):
                    live_jobs.append({
                        "title": str(j.get("title", ""))[:90],
                        "company": str(j.get("company_name", "Tech Co"))[:50],
                        "location": str(j.get("location", "Europe / Remote"))[:45],
                        "source": "Arbeitnow",
                        "salary": "Market Competitive",
                        "skills": sks[:8],
                        "url": j.get("url"),
                    })
    except Exception as e:
        print(f"Arbeitnow skipped: {e}")

    # 3. RemoteOK Public API (includes real salary ranges)
    try:
        r = requests.get("https://remoteok.com/api", headers=headers, timeout=15)
        if r.status_code == 200:
            data = r.json()
            jobs = [x for x in data if isinstance(x, dict) and x.get("position")][:150]
            if jobs:
                sources_active.append("RemoteOK")
            for j in jobs:
                tags = j.get("tags", []) if isinstance(j.get("tags"), list) else []
                txt = f"{j.get('position', '')} {' '.join(map(str, tags))} {j.get('description', '')}"
                sks = extract_skills(txt)
                sal_min = j.get("salary_min") or 0
                sal_max = j.get("salary_max") or 0
                sal_k = ((sal_min + sal_max) / 2000.0) if (sal_min > 20000 and sal_max > 20000) else None
                for sk in sks:
                    counts[sk] = counts.get(sk, 0) + 1
                    if sal_k and 40 <= sal_k <= 320:
                        salary_samples.setdefault(sk, []).append(sal_k)
                if sks and j.get("url"):
                    sal_str = f"${int(sal_min/1000)}K-${int(sal_max/1000)}K" if sal_k else "Remote Global"
                    live_jobs.append({
                        "title": str(j.get("position", ""))[:90],
                        "company": str(j.get("company", "Remote Startup"))[:50],
                        "location": str(j.get("location", "Worldwide"))[:45] or "Worldwide",
                        "source": "RemoteOK",
                        "salary": sal_str,
                        "skills": sks[:8],
                        "url": j.get("url"),
                    })
    except Exception as e:
        print(f"RemoteOK skipped: {e}")

    # 4. Hacker News "Who is Hiring" Algolia API (startup & AI signal)
    try:
        r = requests.get(
            "https://hn.algolia.com/api/v1/search_by_date?tags=comment&query=hiring%20engineer&hitsPerPage=120",
            headers=headers,
            timeout=15,
        )
        if r.status_code == 200:
            hits = r.json().get("hits", [])
            if hits:
                sources_active.append("Hacker News")
            for h in hits:
                txt = str(h.get("comment_text", ""))
                sks = extract_skills(txt)
                for sk in sks:
                    counts[sk] = counts.get(sk, 0) + 1
    except Exception as e:
        print(f"Hacker News skipped: {e}")

    return counts, salary_samples, live_jobs[:150], sources_active


def append_daily_snapshot(date_str: str, counts: dict):
    rows = [{"date": date_str, "skill": sk, "live_mentions": counts.get(sk, 0)} for sk in SKILL_TAXONOMY]
    df_new = pd.DataFrame(rows)
    if HIST_CSV.exists():
        df_old = pd.read_csv(HIST_CSV)
        df_old = df_old[df_old["date"] != date_str]
        df_all = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df_all = df_new
    df_all.to_csv(HIST_CSV, index=False)


def main():
    now = datetime.now(timezone.utc)
    today_str = now.strftime("%Y-%m-%d")

    live_counts, salary_samples, live_jobs, sources_active = fetch_all_live_jobs()
    append_daily_snapshot(today_str, live_counts)
    print(f"Live fetch complete: {len(live_jobs)} listings from {', '.join(sources_active) or 'Fallback'}")

    months = pd.date_range(end=now.replace(day=1), periods=24, freq="MS")
    rng = np.random.default_rng(42)

    panel_rows = []
    for skill, meta in SKILL_TAXONOMY.items():
        base_vol = rng.integers(4500, 8500) if skill in ["Python", "SQL", "AWS", "React / Next.js", "TypeScript", "Docker"] else rng.integers(800, 3000)
        # Blend live RemoteOK salary observations when available
        live_sals = salary_samples.get(skill, [])
        anchored_sal = float(0.65 * meta["base_salary_k"] + 0.35 * np.mean(live_sals)) if len(live_sals) >= 2 else float(meta["base_salary_k"])

        for t, m in enumerate(months):
            season = 1.0 + 0.05 * math.sin(2 * math.pi * (m.month / 12.0))
            growth = max(0.25, (1.0 + meta["trend_slope"]) ** (t / 3.0))
            vol = int(max(80, base_vol * growth * season * rng.normal(1.0, 0.035)))
            if t == len(months) - 1 and skill in live_counts:
                vol = int(vol * (1.0 + min(0.18, live_counts[skill] * 0.0035)))
            sal = round(anchored_sal * (1.0 + (meta["trend_slope"] * 0.35) * (t / 12.0)) + rng.normal(0, 1.4), 1)
            panel_rows.append({"month": m, "month_idx": t, "skill": skill, "category": meta["category"], "job_count": vol, "avg_salary_k": sal, "auto_risk": meta["auto_risk"]})

    df_panel = pd.DataFrame(panel_rows)
    feature_cols = ["month_idx", "lag_1", "lag_2", "lag_3", "roll_3", "mom_pct", "month_sin", "month_cos"]
    rows, mapes = [], []

    for skill, grp in df_panel.groupby("skill"):
        grp = grp.sort_values("month").reset_index(drop=True)
        d = grp.copy()
        d["lag_1"] = d["job_count"].shift(1)
        d["lag_2"] = d["job_count"].shift(2)
        d["lag_3"] = d["job_count"].shift(3)
        d["roll_3"] = d["job_count"].rolling(3).mean().shift(1)
        d["mom_pct"] = d["job_count"].pct_change().shift(1)
        d["month_sin"] = np.sin(2 * np.pi * d["month"].dt.month / 12.0)
        d["month_cos"] = np.cos(2 * np.pi * d["month"].dt.month / 12.0)
        feat = d.dropna().reset_index(drop=True)

        tr, va = feat.iloc[:-3], feat.iloc[-3:]
        model = GradientBoostingRegressor(n_estimators=120, learning_rate=0.06, max_depth=3, random_state=42)
        model.fit(tr[feature_cols], tr["job_count"])
        val_mape = mean_absolute_percentage_error(va["job_count"], model.predict(va[feature_cols])) * 100
        mapes.append(val_mape)

        model.fit(feat[feature_cols], feat["job_count"])
        hist = list(grp["job_count"].values)
        last_m, last_i = grp["month"].iloc[-1], int(grp["month_idx"].iloc[-1])
        for step in range(1, 7):
            nm = last_m + pd.DateOffset(months=step)
            rx = pd.DataFrame([{
                "month_idx": last_i + step, "lag_1": hist[-1], "lag_2": hist[-2], "lag_3": hist[-3],
                "roll_3": np.mean(hist[-3:]), "mom_pct": (hist[-1] - hist[-2]) / max(hist[-2], 1),
                "month_sin": math.sin(2 * math.pi * nm.month / 12.0), "month_cos": math.cos(2 * math.pi * nm.month / 12.0),
            }])
            hist.append(float(max(50.0, model.predict(rx)[0])))

        cur_v, prev_v, fut_v = float(grp["job_count"].iloc[-1]), float(grp["job_count"].iloc[-7]), hist[-1]
        rows.append({
            "skill": skill, "category": grp["category"].iloc[0],
            "current_job_volume": int(cur_v), "forecast_6m_volume": int(fut_v),
            "live_mentions_today": int(live_counts.get(skill, 0)),
            "hist_6m_growth_pct": round((cur_v - prev_v) / max(prev_v, 1) * 100, 2),
            "pred_6m_growth_pct": round((fut_v - cur_v) / max(cur_v, 1) * 100, 2),
            "avg_salary_k": float(grp["avg_salary_k"].iloc[-1]),
            "auto_risk": float(grp["auto_risk"].iloc[0]),
            "val_mape_pct": round(val_mape, 2),
        })

    df_idx = pd.DataFrame(rows)
    minmax = lambda s: (s - s.min()) / max(s.max() - s.min(), 1e-9) * 100
    vel = minmax(0.6 * df_idx["hist_6m_growth_pct"] + 0.4 * df_idx["pred_6m_growth_pct"])
    sal = minmax(df_idx["avg_salary_k"])
    safe = (1.0 - df_idx["auto_risk"]) * 100
    df_idx["resilience_score"] = (0.45 * vel + 0.30 * sal + 0.25 * safe).round(1)
    df_idx["status_tier"] = df_idx["resilience_score"].apply(lambda x: "Booming" if x >= 72 else ("Stable" if x >= 45 else "At-Risk / Saturating"))
    df_idx = df_idx.sort_values("resilience_score", ascending=False).reset_index(drop=True)

    payload = {
        "generated_at": now.strftime("%Y-%m-%d %H:%M UTC"),
        "live_jobs_sampled": len(live_jobs),
        "sources_active": sources_active,
        "model_mape_pct": round(float(np.mean(mapes)), 2),
        "index": df_idx.to_dict(orient="records"),
        "roles": ROLE_PROFILES,
        "taxonomy": SKILL_TAXONOMY,
    }
    DATA_OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    JOBS_OUT.write_text(json.dumps({"generated_at": payload["generated_at"], "jobs": live_jobs}, indent=2), encoding="utf-8")
    print(f"Saved {DATA_OUT} and {JOBS_OUT} ({len(live_jobs)} live jobs, Mean MAPE={payload['model_mape_pct']}%)")


if __name__ == "__main__":
    main()
