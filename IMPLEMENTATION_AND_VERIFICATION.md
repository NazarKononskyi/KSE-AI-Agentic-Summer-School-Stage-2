# Виправлений пакет — інструкція впровадження та перевірки (пласка структура)

Я виправив помилки зі скріншота й **перевірив запуск end-to-end** (пайплайн відпрацьовує,
генерує 8 графіків). Нижче — що було не так, що змінено, як залити на GitHub і перевірити.

## Що було не так і що виправлено

| Помилка | Причина | Виправлення |
|---|---|---|
| `ModuleNotFoundError: No module named 'src'` | файли лежали в корені, а `main.py` імпортував `from src.…` | **пласка структура**: усі модулі в корені, імпорти тепер `from data_loader import …`. Папка `src/` більше не потрібна |
| `ModuleNotFoundError: No module named 'numpy'` | залежності не встановлені | у пакеті є `requirements.txt` + `.devcontainer` (Codespaces сам ставить) + команда нижче |
| CI не запускався | `ci.yml` лежав у корені | у пакеті він на правильному місці: `.github/workflows/ci.yml` |

## Структура (пласка — нічого не переміщати в підпапки)
```
.
├── main.py
├── requirements.txt
├── .gitignore
├── .env.example            # .env гітігнориться
├── data_loader.py
├── preprocessing.py
├── eda.py
├── forecasting.py
├── visualization.py
├── .github/workflows/ci.yml
├── .devcontainer/devcontainer.json
├── data/{sample_alerts.csv, README.md}
└── outputs/figures/
```

## Кроки в Codespace (зараз)
1. **Замініть файли** у репозиторії на ці (усе в корінь). Якщо лишилася папка `src/` — видаліть її:
   ```bash
   rm -rf src
   ```
   Переконайтеся, що `ci.yml` саме в `.github/workflows/`, а не в корені.
2. **Встановіть залежності** (це і прибирає `No module named numpy`):
   ```bash
   pip install -r requirements.txt
   ```
3. **Дані**: переконайтеся, що є `data/sample_alerts.csv`. Якщо ні — завантажте одним рядком:
   ```bash
   python -c "from data_loader import download_reference_dataset; download_reference_dataset('volunteer','data/sample_alerts.csv')"
   ```
4. **Запуск**:
   ```bash
   python main.py
   ```

## Як зрозуміти, що працює (я це вже прогнав — ось очікуване)
У консолі мають зʼявитися `EDA SUMMARY`, рядок `ADF:`, таблиця метрик і `KEY FINDINGS`,
а в `outputs/figures/` — **8 PNG**. Очікувані числа (бектест 30 днів, RMSE):
SARIMA ≈ **21.5**, naive ≈ 21.97, seasonal-naive ≈ 36.7; прогноз на 14 днів ≈ 100/день.

**CI на GitHub:** після `git push` вкладка **Actions** → workflow `CI` має стати зеленим ✓
(він ставить залежності й проганяє `python main.py`). У бейджі README підставте свій
`<YOUR_USERNAME>/<YOUR_REPO>`.

**Чек-лист:**
- [ ] `pip install -r requirements.txt` виконано
- [ ] папки `src/` немає; усі `.py` у корені
- [ ] `python main.py` відпрацьовує без помилок, зʼявилося 8 фігур
- [ ] `ci.yml` у `.github/workflows/`; вкладка Actions зелена
- [ ] `.env` НЕ закомічено; є `data/sample_alerts.csv`

## 🔐 Безпека токена (важливо для здачі)
Ваш токен зʼявився у відкритому вигляді в AI-чаті, який ви здаєте як лог — вважайте його
скомпрометованим. **Перегенеруйте новий** на https://alerts.in.ua/api-request, впишіть у
`.env`, а старий заберіть з лога (або здавайте з уже заміненим). `.env` ніколи не комітьте.
API потрібен лише для `--fetch` / `--fetch-active`; основний аналіз працює з CSV без токена.

## Фінальний коміт
```bash
git add .
git commit -m "Flat layout: fix imports, add requirements/devcontainer, working pipeline + CI"
git push
```
Далі: посилання на репозиторій + експорт цього AI-діалогу + рефлексія (~100 слів, plain text) → у форму.
