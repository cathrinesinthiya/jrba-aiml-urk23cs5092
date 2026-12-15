jrba-aiml-URK23CS5092
# JRBA AI/ML Developer - Malligai Fibernet
===

# 

# Churn prediction, support-ticket classification and bug-fixed ML helpers for Malligai Fibernet (MFN).

# 

# \## How to run

# 

# Run every command from the top folder of this repository.

# 

# &#x20;   python -m venv .venv

# &#x20;   .venv\\Scripts\\activate

# &#x20;   pip install -r requirements.txt

# 

# | Command | What it does |

# |---|---|

# | `python prep.py` | Cleans data/customers.csv, prints 4 summary lines, writes out/customers\_clean.csv and out/eda.png |

# | `python train.py` | Trains 4 churn models plus the leakage run, prints the fairness report, writes out/metrics.json |

# | `python tickets.py "<ticket text>"` | Sorts a support ticket into a category, or says needs\_human when unsure |

# 

# Tests: `python -m pytest`

