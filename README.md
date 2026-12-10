# Global Skill-Shift & AI-Resilience Live Index (Firebase Spark Free Plan)

100% Free, Zero-Backend-Cost deployment architecture for **Firebase Hosting (Spark Plan)**:
- **ML Pipeline (Google Colab):** Fetches live global tech jobs, runs Gradient Boosting 6-month forecasting, computes Resilience Scores, and exports `public/data/skill_index.json`.
- **Static Web App (`public/index.html`):** Runs PDF resume parsing (PDF.js), weighted cosine-similarity matching, What-If ROI skill recommendations, interactive Plotly charts, and 1080x1080 Viral Skill DNA Card PNG generation 100% client-side in the browser—zero paid Cloud Functions!

## Deploy Free on Firebase Hosting (3 Commands)
1. Install Firebase CLI (once):
   ```bash
   npm install -g firebase-tools
   ```
2. Login & connect your free Firebase Spark project (create one at https://console.firebase.google.com):
   ```bash
   firebase login
   firebase use --add
   ```
3. Deploy live worldwide:
   ```bash
   firebase deploy --only hosting
   ```
Your app will be live at `https://<your-project-id>.web.app`!
