// Runtime API base URL for split Vercel frontend -> Railway backend deployment.
// Locally (or behind a same-origin proxy), this stays "" so calls hit /api/*.
// On Vercel, the buildCommand in vercel.json injects process.env.API_BASE_URL here.
window.__API_BASE_URL__ = window.__API_BASE_URL__ || "";
