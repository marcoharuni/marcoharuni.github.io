# VIX website

A plain website: no build step. Open `index.html` through any web server.

- `index.html` and `style.css`: the page and its design
- `stage.js`: the colours, the small week, the before and after picture, and the wall of posters
- `app.js`: making a post, the camera, speaking, languages and learning
- `vercel.json`: on Vercel, passes every `/api` request on to the VIX server

## Put it online

**Vercel:** import this repository, set Root Directory to `website`, set Framework Preset to Other, and deploy.

**GitHub Pages:** copy everything in this folder into the `vix` folder of `marcoharuni/marcoharuni.github.io` and push.
