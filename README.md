# WildfireAI — wildfire image screening and assessment

A full-stack educational/research starter: React + Vite frontend, Supabase Auth/Postgres/Storage, FastAPI inference API, and a Jupyter notebook that compares transfer-learning classifiers.

> **Safety:** This is an experimental image-screening aid, not an emergency service or an operational early-warning system. It can miss fires or produce false alarms. Never use a "No fire" result to conclude an area is safe. Verify concerns with local authorities and official fire services.

## Architecture
- `frontend/`: React app, Supabase email/password auth, upload/history pages, PDF export.
- `backend/`: FastAPI service. Loads the trained model exported by the notebook.
- `machine-learning/Wildfire_Detection.ipynb`: data preparation, training, comparison and export.
- `supabase/schema.sql`: tables, Row Level Security and private image bucket setup.
- Deployment: frontend on Vercel; API separately on Render or Railway (split deployment).

## 1) Prerequisites
- Node.js 20+
- Python 3.10 or 3.11
- Jupyter Notebook / JupyterLab
- Supabase project
- Optional GPU for notebook training

## 2) Supabase setup
1. Create a project at https://supabase.com.
2. Open SQL Editor and run `supabase/schema.sql`.
3. In Project Settings → API, copy Project URL and `anon` key.
4. Create frontend `.env` from `frontend/.env.example` and fill:
   - `VITE_SUPABASE_URL`
   - `VITE_SUPABASE_ANON_KEY`
   - `VITE_API_URL` (local API `http://127.0.0.1:8000`)
5. In Authentication → URL Configuration, add local URL `http://localhost:5173` and your deployed Vercel URL to Site URL / Redirect URLs.
6. The SQL creates a **private** bucket called `wildfire-uploads`. RLS policies restrict each user's records and files to their own UID.

## 3) Train the model in notebook
1. Open `machine-learning/Wildfire_Detection.ipynb` in Jupyter or Google Colab.
2. Download D-Fire from the official repository/download link in the notebook. Read the dataset terms and retain required attribution. The D-Fire collection has fire, smoke, fire+smoke and no-fire categories and YOLO labels; it is not a guarantee of performance on every region/camera.
3. Put images and matching YOLO `.txt` labels into `machine-learning/data/images` and `machine-learning/data/labels`. The notebook converts image-level presence of fire/smoke annotations into `fire` vs `no_fire` image classes. For a true smoke-only class or object localization, extend to detection training rather than treating smoke as a fire.
4. Run all cells. It creates a stratified train/validation/test split, compares MobileNetV3-Large, ResNet50 and EfficientNet-B0, selects by validation F1, evaluates once on the test split, and exports:
   - `backend/models/wildfire_classifier.pth`
   - `backend/models/model_metadata.json`
5. Copy the exported `backend/models/` directory into the backend deployment artifact / repository. Model weights are intentionally not bundled in this ZIP because they must be trained on your dataset and may be large.

### Notebook data format
The notebook expects:
```
machine-learning/data/
  images/  (jpg/jpeg/png)
  labels/  (matching YOLO txt files; empty/missing label means no object)
```
If your source is already arranged in `fire/` and `no_fire/` folders, use the notebook's optional `CLASS_FOLDERS` mode and point `DATA_ROOT` to that directory. Always inspect labels before training.

## 4) Run locally

### Backend
```bash
cd backend
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload --host 127.0.0.1 --port 8000
```
Health check: http://127.0.0.1:8000/health

Without trained weights, `/predict` deliberately returns HTTP 503. Train the notebook first and put weights in `backend/models/`.

### Frontend
```bash
cd frontend
npm install
copy .env.example .env   # Windows; on macOS/Linux use cp
npm run dev
```
Open http://localhost:5173. Register a user, sign in, upload an image. If the API is unavailable or has no model, the UI shows an error rather than inventing a prediction.

## 5) Deploy
### API (Render recommended)
- Create a Web Service from the repository, set Root Directory to `backend`.
- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`
- Set `FRONTEND_ORIGINS` to your Vercel URL (comma-separated).
- Ensure `models/wildfire_classifier.pth` and `models/model_metadata.json` are present in the backend deploy artifact. For large models, use a private model artifact store or persistent download step; do not commit secrets.
- Copy the service URL into Vercel's `VITE_API_URL`, then redeploy frontend.

### Frontend (Vercel)
- Import repository into Vercel.
- Root Directory: `frontend`
- Framework preset: Vite
- Build command: `npm run build`
- Output directory: `dist`
- Add `VITE_SUPABASE_URL`, `VITE_SUPABASE_ANON_KEY`, `VITE_API_URL` environment variables.
- Redeploy after setting variables.

The Supabase anon key is intended for browser use when RLS is correctly configured. **Never expose the Supabase service-role key** or API secrets in Vite variables.

## 6) Notes and limitations
- The model is a binary image-level classifier (fire present / no fire) derived from labels. It is not a geographic fire locator, satellite hotspot detector, smoke-vs-fog discriminator, fire perimeter mapper, or fire-spread predictor.
- Dataset split is image-level. For video frames or camera sequences, split by source/camera/event to reduce leakage.
- Report accuracy, precision, recall, F1 and ROC-AUC. Prioritize recall for screening but inspect false positives; tune thresholds on validation data only.
- Use geographically and temporally separate external test data before making any real-world claim.
- The PDF is a user-generated summary of the model output and is not an official incident report.
