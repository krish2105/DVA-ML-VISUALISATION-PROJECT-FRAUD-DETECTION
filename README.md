# ML Visualization Workshop

## Large-Scale Data Visualization for AI Engineers
### Predicting Money Laundered Transactions — Sampling, Aggregation & Model Monitoring

---

## 🎯 Overview

This workshop demonstrates an end-to-end AI engineering workflow showing how sampling and aggregation strategies affect machine learning model performance when working with large-scale imbalanced datasets.

### What's Included

1. **Synthetic Data Generator** — Python script generating 1M+ money laundering transaction records
2. **ML Experimentation Pipeline** — Compare sampling strategies and their impact on model performance
3. **Active Learning Module** — Uncertainty-based intelligent sampling
4. **Real-time Monitoring Dashboard** — Next.js + Tailwind CSS dashboard to visualize results

---

## 🏗️ Project Structure

```
ml-visualization-workshop/
├── docker-compose.yml          # Orchestrates all services
├── README.md
│
├── data-generator/             # Synthetic data generation
│   ├── Dockerfile
│   ├── requirements.txt
│   └── generate_data.py
│
├── ml-pipeline/                # ML experiments
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── src/
│   │   ├── sampling_strategies.py
│   │   ├── model_training.py
│   │   ├── active_learning.py
│   │   └── utils.py
│   └── experiments/
│       └── run_experiments.py
│
├── api/                        # FastAPI backend
│   ├── Dockerfile
│   ├── requirements.txt
│   └── main.py
│
└── dashboard/                  # Next.js frontend
    ├── Dockerfile
    ├── package.json
    ├── app/
    │   ├── page.tsx
    │   ├── layout.tsx
    │   └── components/
    └── lib/
        └── api.ts
```

---

## 🚀 Quick Start

### Prerequisites

- Docker & Docker Compose installed
- At least 8GB of RAM available
- ~5GB of disk space

### Run Everything

```bash
# Navigate to project directory
cd ml-visualization-workshop

# Build and run all services
docker-compose up --build

# Or run in detached mode
docker-compose up -d --build
```

### Step-by-Step Execution

```bash
# Step 1: Generate synthetic data only
docker-compose up data-generator

# Step 2: Run ML experiments
docker-compose up ml-pipeline

# Step 3: Start API and Dashboard
docker-compose up api dashboard
```

### Access the Application

| Service | URL | Description |
|---------|-----|-------------|
| Dashboard | http://localhost:3000 | Main visualization interface |
| API Docs | http://localhost:8000/docs | FastAPI Swagger documentation |
| API Health | http://localhost:8000 | Health check endpoint |

---

## 📊 Workshop Components

### Part 1: Sampling Strategy Comparison

Compare how different sampling strategies affect model performance on imbalanced data:

- **Random Sampling**: Naïve approach without considering class distribution
- **Stratified Sampling**: Preserves class distribution in samples
- **Cluster-based Sampling**: Ensures coverage of feature space using K-Means

### Part 2: Active Learning with Uncertainty Sampling

Implement uncertainty-based sampling where the model guides data selection:

1. Train baseline model on small sample
2. Identify points where model is most uncertain (high entropy)
3. Add uncertain points to training set
4. Measure performance improvement vs random sampling

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| Data Generation | Python, NumPy, Pandas |
| ML Pipeline | Scikit-learn, XGBoost |
| Backend API | FastAPI (Python) |
| Frontend Dashboard | Next.js 14, Tailwind CSS, Recharts |
| Containerization | Docker, Docker Compose |

---

## 📈 Dataset Details

### Money Laundering Transaction Data

- **Total Records**: 1,000,000 transactions
- **Positive Class (Fraud)**: ~1.5% (15,000 records)
- **Negative Class (Normal)**: ~98.5% (985,000 records)
- **Features**: 18 attributes including transaction amount, account ages, country codes, etc.

---

## 🧹 Cleanup

```bash
# Stop all services
docker-compose down

# Remove volumes (reset all data)
docker-compose down -v

# Remove images
docker-compose down --rmi all
```

---

## 📝 Key Takeaways

### Part 1 Insights
- Random sampling on imbalanced data leads to poor minority class detection
- Stratified sampling preserves class distribution but may miss edge cases
- Cluster-based sampling ensures feature space coverage

### Part 2 Insights
- Active learning reduces labeling costs by selecting most informative samples
- Uncertainty sampling focuses on decision boundaries
- Performance gains diminish after model "saturates" on available information

---

## 🎓 Workshop Credits

**Workshop: Large-Scale Data Visualization for AI Engineers**  
SP Jain School of Global Management — MAIB Program

---

## 📄 License

This project is for educational purposes as part of the Data Visualization & Analytics workshop.
