# ColabEval — Static Netlify Site + Google Colab GPU Runner

A fast, zero-build static web app (hosted on **Netlify**) connected directly to a **Google Colab** FastAPI GPU backend via **Cloudflare Tunnel** (zero signup) or **ngrok** (free permanent URL).

## What It Does
1. **Model & Dataset Evaluator:** Pick a model and dataset on the website -> runs on Google Colab with **in-memory model & dataset caching** -> streams live logs, metrics, and a confusion matrix heatmap back to the browser.
2. **Python Code Runner:** Write or paste Python code on the website -> executes directly inside Google Colab -> streams `stdout`/`stderr` live and automatically renders any `matplotlib` `plt.show()` plots.
3. **Two-Way Colab Sync:** Run code manually inside a Google Colab cell and call `publish_result(...)` -> the output appears immediately in the website's **Results & Compare** tab.
4. **Offline Demo Mode:** Even when Colab is turned off, the static Netlify site stays online, shows saved evaluation history, and lets visitors run simulated demos.

---

## Project Structure

```text
.
├── netlify.toml                  # Tells Netlify to publish the `site/` folder
├── site/                         # Static website (zero build step!)
│   ├── index.html
│   ├── styles.css
│   └── app.js
└── colab/
    ├── colab_backend.ipynb       # Upload this directly to Google Colab & Run All
    └── server.py                 # Standalone FastAPI server (for local testing too)
```

---

## Step 1: Deploy the Static Website to Netlify (2 minutes)

**Easiest way (Drag & Drop):**
1. Go to [app.netlify.com/drop](https://app.netlify.com/drop).
2. Drag and drop the `site/` folder onto the page.
3. Netlify gives you a permanent `https://your-site.netlify.app` URL immediately.

**Or via GitHub:** Push this repository to GitHub and import it in Netlify—`netlify.toml` automatically sets `publish = "site"`.

---

## Step 2: Start the Google Colab Backend (2 minutes)

1. Open [Google Colab](https://colab.research.google.com/) -> **File -> Upload notebook** -> choose `colab/colab_backend.ipynb`.
2. Go to **Runtime -> Change runtime type** -> pick a GPU (e.g. **T4** / **L4** / **A100** using your Colab credits).
3. In **Cell 2 (Configuration)**:
   - Leave `TUNNEL_PROVIDER = "cloudflare"` for an instant HTTPS URL with **no account required**, **OR**
   - Switch to `TUNNEL_PROVIDER = "ngrok"` and paste your free ngrok auth token + free static domain so your URL **never changes** across Colab restarts.
   - Set a simple `PASSCODE` (e.g. `"demo123"`) so random scanners can't use your Colab credits.
4. Click **Runtime -> Run All**.
5. Copy the printed HTTPS URL (e.g., `https://xxxx.trycloudflare.com`).

---

## Step 3: Connect Website -> Colab

1. Open your Netlify site.
2. Paste the Colab Tunnel URL and your Passcode into **Connection Settings** -> click **Connect**.
3. **Pro tip for presentations:** Share a pre-configured link like:
   ```text
   https://your-site.netlify.app/?backend=https://your-domain.ngrok-free.app
   ```
   Anyone opening that link automatically connects to your active Colab runtime!

---

## Local Testing (Without Colab)

You can test the full stack right on your laptop:

```bash
pip install fastapi uvicorn scikit-learn matplotlib numpy
python colab/server.py
```

Then open `site/index.html` (or serve `site/` with `python -m http.server 3000 -d site`) and connect to `http://127.0.0.1:8000`.

---

## Adding Your Own Models & Datasets

Edit `get_catalog()` and `evaluate_model()` in `colab/server.py` (or Cell 3 of `colab/colab_backend.ipynb`) to register your own PyTorch, Hugging Face, or scikit-learn models and Google Drive datasets. Because the website fetches `/catalog` dynamically on connect, new models and datasets appear in the dropdowns automatically—no Netlify redeploy required!
