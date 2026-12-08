# Deployment checklist

## Supabase
- Run `supabase/schema.sql`.
- Configure Auth email confirmation and redirect URLs.
- Keep bucket private; RLS policies are part of the schema.

## API on Render
- Root directory `backend`
- Build: `pip install -r requirements.txt`
- Start: `uvicorn app:app --host 0.0.0.0 --port $PORT`
- Environment: `FRONTEND_ORIGINS=https://YOUR-APP.vercel.app`
- Include trained `models/` artifacts in deployment.

## React on Vercel
- Root directory `frontend`
- Build `npm run build`; output `dist`
- Set VITE_SUPABASE_URL, VITE_SUPABASE_ANON_KEY and VITE_API_URL.
- Add Vercel URL to Supabase Auth redirect URLs.
