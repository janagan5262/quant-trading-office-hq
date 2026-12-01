# Multi-Agent Quant Trading Network, 3D Office HQ & Forex Intelligence Desk

Institutional multi-agent quantitative research, 3D WebGL Trading Floor HQ (`/office`), 12-Agent Two-Sided Forex Intelligence Desk (`/forex`), and 51-Specialist Control Center (`/`), strictly locked to **Capital.com DEMO** (`REAL_MONEY_HARD_DISABLED = True`).

## How to Share With a Friend (2 Options)

### Option A — Instant Read/View Access (Zero Install)
Share your live 24/7 cloud links directly (runs safely in isolated simulation mode with zero access to your private `.env` credentials):
- **3D Quant Office HQ:** `https://quant-trading-office-production.up.railway.app/office`
- **Multi-Agent Forex Desk:** `https://quant-trading-office-production.up.railway.app/forex`
- **51-Specialist Control Center:** `https://quant-trading-office-production.up.railway.app/`

### Option B — Give Your Friend Their Own Standalone Setup (3 Commands)
1. **Clone & install dependencies:**
   ```bash
   git clone https://github.com/janagan5262/quant-trading-office-hq.git
   cd quant-trading-office-hq
   pip install -r requirements.txt
   ```
2. **(Optional) Connect their own Capital.com DEMO account:**
   Copy `.env.example` to `.env` and fill in their own Capital.com DEMO API key, email, custom API password, and demo sub-account ID. *(Without `.env`, everything runs out-of-the-box in simulated paper-trading mode.)*
3. **Launch all 3 dashboards + 5-minute Auto-Pilot:**
   ```bash
   python -u -m quant_trading_network.cli serve --host 0.0.0.0 --port 8765
   ```
   Open `http://127.0.0.1:8765/office`, `http://127.0.0.1:8765/forex`, and `http://127.0.0.1:8765/`.
