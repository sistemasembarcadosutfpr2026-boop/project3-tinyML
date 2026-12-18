# Relatório Técnico — Estimação de SOC em Veículos Elétricos via Random Forest & INT8

## 1. Fundamentação Científica
Baseado em Sulaiman & Mustaffa (2024), que avaliaram Random Forest (25, 50, 75 e 100 árvores) com validação cruzada *k*-fold (*k = 5*) sobre 70 viagens reais de um BMW i3 (60 Ah, amostragem OBD 1 Hz), demonstrando superioridade do **RF com 25 árvores** (RMSE 5,9028%, MAE 4,4321%) frente ao Extreme Learning Machine (ELM, RMSE 6,3127%).

## 2. Validação na Base A123 (25 °C · DST, US06, FUDS)
- Total de instâncias limpas: **43.950**
- Entradas (4D): Tensão (V), Corrente (A), Temperatura da Bateria (°C) e Temperatura Ambiente (°C).
- Saída: State of Charge (`SOC %`).

| Modelo | RMSE (%) | MAE (%) | MAX (%) | Latência / Amostra |
| :--- | ---: | ---: | ---: | ---: |
| RF (25 árvores) FP32 | 8.760 | 5.552 | 57.85 | 6.5 µs |
| RF (25 árvores) INT8 | 9.507 | 6.508 | 56.87 | 5.3 µs |
| ELM Baseline | 13.701 | 11.511 | 90.44 | 4.3 µs |

## 3. Conclusão Edge-to-Cloud
A quantização simétrica/afim em 8 bits (`INT8`) reduz drasticamente a pegada de memória para execução determinística em microsegundos no Raspberry Pi, mantendo o processamento em nuvem (FP32 + Gemini API) para auditoria histórica contra bases Excel/CSV e diagnósticos térmicos avançados.
