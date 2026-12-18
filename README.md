# EV SOC Random Forest Lab — Pacote Completo VS Code

Simulação animada em HTML, CSS, JavaScript e JSON para estimação de **State of Charge (SOC)** em veículos elétricos com **Random Forest** e quantização **INT8**, baseada no artigo:

> **Mohd Herwan Sulaiman, Zuriani Mustaffa (2024)** — *State of charge estimation for electric vehicles using random forest*. Green Energy and Intelligent Transportation, 3, 100177. DOI: 10.1016/j.geits.2024.100177

## Como executar no VS Code (igual ao Preview)

1. Descompacte o pacote e abra esta pasta no **Visual Studio Code**.
2. Instale a extensão recomendada **Live Server** (`ritwickdey.LiveServer`).
3. Clique com o botão direito em `index.html` → **Open with Live Server** (ou clique em **Go Live** na barra inferior).
   - Alternativa via terminal: `npx serve .` ou `python3 -m http.server 5500`.

## Arquivos incluídos

- `index.html`, `styles.css`, `app.js` — Simulação interativa completa (célula animada, barras das 25 árvores, registradores INT8, gráficos SVG com crosshair, comparação Nuvem vs Excel/CSV e 7 entregáveis).
- `data/model_rf100_fp32.json` — Ensemble Random Forest FP32 (100 árvores treinadas na base A123).
- `data/model_rf100_int8.json` — Ensemble quantizado em inteiros de 8 bits (`[-128..127]`).
- `data/dataset_a123_sample.json` — Séries temporais reais das células `A1-007` e `A1-008` nos ciclos `DST`, `US06` e `FUDS`.
- `data/dataset_a123_sample.csv` — Planilha CSV pronta para abrir no Excel ou testar o upload comparativo na aba **Cloud & Excel**.
- `edge_raspberry_pi/raspberry_pi_soc_inference.py` — Inferência embarcada 1 Hz em Python para Raspberry Pi 4B/5.
- `cloud_gemini/ai_studio_prompt.txt` & `cloud_gemini/gemini_prototype.mjs` — Prompt do Google AI Studio e protótipo oficial `@google/genai`.
