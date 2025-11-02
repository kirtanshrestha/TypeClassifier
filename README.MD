# 🎬 Netflix Type Classifier

This project uses **Machine Learning (Logistic Regression)** to predict whether a Netflix title is a **Movie** or a **TV Show** based on its metadata such as duration, release year, and country.

---

## 📘 Overview

Netflix contains thousands of titles with varying metadata.  
This project trains a **logistic regression classifier** to identify if a given title is a *Movie* or *TV Show* based on numerical and categorical features.

### 🔍 Features Used
- **release_year** — year of release  
- **duration_minutes** — movie duration or 0 for TV Shows  
- **country** — one-hot encoded country field  
- *(genre columns are created but not used in this version)*  

### 🎯 Target Variable
- **type** — either `Movie` or `TV Show`

---

## ⚙️ Installation

Clone the repository:
```bash
git clone https://github.com/<yourusername>/TypeClassifier.git
cd TypeClassifier
