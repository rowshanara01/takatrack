#### TakaTrack

> Turn mobile-money and bank SMS messages into an automatic, categorized expense tracker.

![Python](https://img.shields.io/badge/Python-100%25-3776AB?logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

#### Table of Contents

- [About](#about)
- [Features](#features)
- [How It Works](#how-it-works)
- [Project Structure](#project-structure)
- [Tech Stack](#tech-stack)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Model and Report](#model-and-report)
- [Data and Privacy](#data-and-privacy)
- [Troubleshooting](#troubleshooting)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [Contributors](#contributors)
- [License](#license)

#### About

**TakaTrack** reads transaction SMS messages (for example from mobile financial services and banks), extracts the amount, type and merchant, and uses a machine learning model to automatically assign each transaction to a spending category. It then produces a summary report so you can see where your money (taka) goes.

#### Features

- **SMS parsing:** extracts amount, transaction type (sent, received, payment, cash out, etc.), counterparty and date from raw SMS text
- **Automatic categorization:** an ML model labels each transaction (food, transport, bills, shopping, etc.)
- **Synthetic data generator:** create realistic sample data for training and testing without using real messages
- **Saved model:** the trained model is stored as `takatrack_model.joblib` for quick reuse
- **Reports:** summary metrics in `takatrack_report.json` and a chart in `takatrack_report.png`
- **App interface:** run `app.py` to use TakaTrack interactively

#### How It Works

1. **Generate or collect data** with `generate_data.py` (synthetic SMS) or your own messages.
2. **Parse each SMS** with `sms_parser.py` to get structured fields.
3. **Label** transactions (`labeled.csv` holds the labeled training data).
4. **Train** a text classification model in `takatrack.py` and save it to `takatrack_model.joblib`.
5. **Evaluate and report:** metrics go to `takatrack_report.json`, charts to `takatrack_report.png`.
6. **Use the app** (`app.py`) to categorize new SMS and view spending summaries.

> Adjust these steps to match exactly what your code does.

#### Project Structure

```
takatrack/
├── data/                      # Raw / generated SMS data
├── app.py                     # Application entry point
├── generate_data.py           # Creates synthetic SMS data
├── sms_parser.py              # Extracts fields from SMS text
├── takatrack.py               # Training, evaluation and reporting pipeline
├── labeled.csv                # Labeled transactions for training
├── takatrack_model.joblib     # Trained model
├── takatrack_report.json      # Evaluation metrics
├── takatrack_report.png       # Report chart
├── requirements.txt           # Python dependencies
└── README.md
```

#### Tech Stack

| Purpose            | Technology                                  |
|--------------------|---------------------------------------------|
| Language           | Python 3.10+ (100%)                         |
| Machine learning   | scikit-learn, joblib (model saving)         |
| Data handling      | pandas, NumPy                               |
| Charts             | matplotlib                                  |
| App                | See `app.py` (for example Streamlit or Flask) |

> Check `requirements.txt` and update this table to match your real dependencies.

#### Getting Started

#### Prerequisites

- [Python](https://www.python.org/downloads/) 3.10 or later
- [pip](https://pip.pypa.io/)
- [Git](https://git-scm.com/)

#### Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/rowshanara01/takatrack.git
   cd takatrack
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv venv

   #### Linux / macOS
   source venv/bin/activate

   #### Windows
   venv\Scripts\activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

#### Usage

Generate sample data:

```bash
python generate_data.py
```

Train the model and create the report:

```bash
python takatrack.py
```

Run the app:

```bash
# If the app uses Streamlit
streamlit run app.py

#### If the app uses Flask
python app.py
```

Parse a single SMS from Python:

```python
from sms_parser import parse_sms

result = parse_sms("You have received Tk 500.00 from 01XXXXXXXXX. Balance Tk 1,250.00")
print(result)
```

> The function name `parse_sms` is an example. Use the actual function name from `sms_parser.py`.

## Model and Report

After training, two report files are produced:

- `takatrack_report.json`: accuracy, precision, recall, F1 score and per-category results
- `takatrack_report.png`: a visual summary (for example spending by category or a confusion matrix)

Add the chart to this README after training:

```markdown
![TakaTrack report](takatrack_report.png)
```

#### Data and Privacy

SMS messages contain sensitive financial information. Please:

- Use the synthetic data from `generate_data.py` for demos and public sharing
- Never commit real SMS messages, phone numbers, account numbers or balances
- Keep any real data in the `data/` folder and add it to `.gitignore`
- Process messages locally and do not send them to third parties

#### Troubleshooting

| Problem                          | Fix                                                                 |
|----------------------------------|---------------------------------------------------------------------|
| `ModuleNotFoundError`            | Activate the virtual environment and rerun `pip install -r requirements.txt` |
| Model file not found             | Run `python takatrack.py` to train and create `takatrack_model.joblib` |
| Version warning when loading model | Use the same scikit-learn version used for training              |
| SMS not parsed correctly         | Add a new pattern for that SMS format in `sms_parser.py`            |
| Wrong category predicted         | Add more labeled examples to `labeled.csv` and retrain              |

#### Roadmap

- [ ] Support more banks and mobile financial services
- [ ] Bangla SMS support
- [ ] Monthly budget limits and overspending alerts
- [ ] Export reports as PDF or CSV
- [ ] Add automated tests
- [ ] Add a Dockerfile and CI with GitHub Actions

#### Contributing

Contributions are welcome.

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m "Add your feature"`
4. Push the branch: `git push origin feature/your-feature`
5. Open a pull request

#### Contributors

- **[rowshanara01](https://github.com/rowshanara01)** – Rowshanara Akhter

## License

This project is licensed under the MIT License.
