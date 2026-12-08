// VIX settings. This file is public: never put a secret key here.
const SERVER = "https://vix-api-silk.vercel.app";

// On Vercel, vercel.json passes every /api request on to the server, so the page talks to its own address.
// Everywhere else, the page talks to the server directly.
const onVercel = location.hostname.endsWith(".vercel.app");
export const API_URL = onVercel ? location.origin : SERVER;
