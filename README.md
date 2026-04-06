# AI Financial Coach

A finance assistant app built with Streamlit and Google ADK for day-to-day budgeting decisions.

The app accepts real transaction data, runs multi-agent analysis, and gives a focused output for spending control, savings planning, and optional debt strategy.

## Product snapshot

- Input options: PDF bank statements, CSV transactions, manual entry
- Core analysis: Budget + Savings
- Optional analysis: Debt Reduction (can be disabled to reduce API usage)
- Output style: trend cards, coach summary, event-driven analysis timeline

## Stack (Google ADK)

<p align="left">
  <img src="https://adk.dev/assets/agent-development-kit.png" alt="Google ADK" width="260" />
</p>

- Google Agent Development Kit (ADK)
- Gemini model integration via ADK
- Streamlit frontend
- Pandas + Plotly for data and visualization
- pdfplumber for PDF statement parsing

## Architecture visuals

### ADK Event Loop (official)

![ADK Event Loop](https://adk.dev/assets/event-loop.png)

Source: https://adk.dev/runtime/event-loop/

### ADK Invocation Flow (official)

![ADK Invocation Flow](https://adk.dev/assets/invocation-flow.png)

Source: https://adk.dev/runtime/event-loop/

## How it works

1. User provides income and transaction data.
2. Streamlit starts analysis.
3. ADK runner emits events from each stage.
4. UI timeline is updated by real event authors.
5. Budget and savings results are shown.
6. Debt results are shown only when debt analysis is enabled.

## Local setup

### 1) Create and activate virtual environment

```powershell
python -m venv .venv
& ".\.venv\Scripts\Activate.ps1"
```

### 2) Install dependencies

```powershell
uv pip install -r requirements.txt
```

Fallback:

```powershell
pip install -r requirements.txt
```

### 3) Configure environment

Create `.env` in the project root:

```env
GOOGLE_API_KEY=your_api_key_here
```

### 4) Run

```powershell
streamlit run app.py
```

## Notes

- Currency output is displayed in rupees (`₹`).
- PDF parsing is strongest for machine-generated statements.
- To save cost, disable debt analysis in the Debt Information section before running analysis.

## References

- ADK docs: https://adk.dev/
- ADK Runtime Event Loop: https://adk.dev/runtime/event-loop/
- Streamlit docs: https://docs.streamlit.io/
