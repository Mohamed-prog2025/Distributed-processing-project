<div align="center">

# ⚡ Distributed Processing Project

### Parallel and Distributed Computing

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![Dask](https://img.shields.io/badge/Dask-Distributed-orange)
![Project](https://img.shields.io/badge/Project-Academic-purple)

**A unified execution environment for exploring parallel and distributed processing through computational algorithms, performance monitoring, and scalability analysis.**

</div>

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Performance Dashboard](#-performance-dashboard)
- [Project Objectives](#-project-objectives)
- [Execution Modes](#-execution-modes)
- [Implemented Algorithms](#-implemented-algorithms)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Technologies](#-technologies)
- [Repository Structure](#-repository-structure)
- [Installation](#-installation)
- [Documentation](#-documentation)
- [Team](#-team)

---

## 🎯 Overview

The Distributed Processing Project explores the concepts of parallel and distributed computing through a unified execution engine.

The project provides an environment for executing different computational algorithms using multiple processing strategies and comparing their performance.

It focuses on execution efficiency, resource utilization, workload distribution, scalability, and fault tolerance.

## 🖥️ Performance Dashboard

The project includes a Performance Results Dashboard that provides a visual overview of computational experiments and performance measurements.

<div align="center">

### 📊 Dashboard Preview

<img src="assets/WhatsApp%20Image%202026-12-06%20at%201.04.38%20AM.jpeg" alt="Performance Results Dashboard" width="100%">

</div>

### Dashboard Highlights

- Algorithms covered and performance measurements.
- Best speedup achieved.
- Comparison between different execution strategies.
- Algorithm-specific performance charts.
- Fault tolerance results.
- Performance visualization and analysis.

## 🎯 Project Objectives

- Understand parallel and distributed computing.
- Compare different execution strategies.
- Evaluate computational performance.
- Analyze CPU and memory utilization.
- Explore workload distribution and load balancing.
- Study scalability under different workloads.
- Investigate fault tolerance.
- Visualize experimental results.

## ⚙️ Execution Modes

The project explores three main execution strategies:

| Execution Mode | Description |
|---|---|
| Sequential | Executes tasks one after another. |
| Multi-Core | Uses multiple CPU cores for parallel processing. |
| Distributed | Distributes computational tasks using Dask Distributed. |

## 🧮 Implemented Algorithms

The project covers several computational algorithms:

### 1. K-Means Clustering
A clustering algorithm that groups data points based on similarity.

### 2. Breadth-First Search (BFS)
A graph traversal algorithm that explores nodes level by level.

### 3. Degree Centrality
A graph analysis measure used to determine the connectivity of nodes.

### 4. Monte Carlo Simulation
A computational technique based on repeated random sampling.

### 5. PageRank
A graph-based algorithm used to estimate the importance of nodes.

## ✨ Key Features

- Unified Execution Engine.
- Sequential, Multi-Core, and Distributed Execution.
- Computational Algorithm Integration.
- Performance Monitoring.
- Load Balancing.
- Fault Tolerance.
- Scalability Experiments.
- Performance Comparison.
- Results Visualization.
- Graphical Dashboard.

## 🏗️ System Architecture

The project follows a modular architecture connecting computational algorithms with different execution strategies.

```mermaid
flowchart TD
    A[Input Data] --> B[Algorithm Selection]
    B --> C[Unified Execution Engine]

    C --> D[Sequential Execution]
    C --> E[Multi-Core Execution]
    C --> F[Dask Distributed Execution]

    D --> G[Results]
    E --> G
    F --> G

    C --> H[Performance Monitoring]
    H --> I[Performance Analysis]
    I --> J[Dashboard & Visualization]
```

## 🛠️ Technologies

| Technology | Purpose |
|---|---|
| Python | Main Programming Language |
| Dask | Distributed Computing |
| NumPy | Numerical Computing |
| Pandas | Data Processing |
| Scikit-learn | Machine Learning |
| NetworkX | Graph Processing |
| Matplotlib | Data Visualization |
| PSUtil | Resource Monitoring |
| Pytest | Testing |

## 📂 Repository Structure

```text
Distributed-processing-project/
│
├── README.md
│
├── assets/
│   └── Dashboard Image
│
├── organized/
│   └── Main Project Implementation
│
└── Team/
    └── Team Contributions
```

## ⚙️ Installation

### Prerequisites

- Python 3.x
- Git
- pip

### Clone the Repository

```bash
git clone https://github.com/Mohamed-prog2025/Distributed-processing-project.git
```

### Navigate to the Project

```bash
cd Distributed-processing-project/organized
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

## 📚 Documentation

For detailed implementation information, experiment instructions, and component-specific documentation, visit:

- [Organized Project Documentation](organized/)
- [Project Team Materials](Team/)

## 👥 Team

This project is a collaborative academic project developed by the team members, with contributions covering execution engine development, computational algorithms, monitoring, scalability, fault tolerance, visualization, and graphical interface development.

---

<div align="center">

## ⚡ Distributed Processing Project

**Exploring the Power of Parallel and Distributed Computing**

*Parallelism • Distributed Systems • Performance • Scalability*

</div>
## 👥 Our Team

We are a team of 10 members, each contributing to a different component of the Distributed Processing Project.

| # | Team Member | Responsibility |
|---|---|---|
| 1 | Judy | Execution Engine & Demo Algorithms |
| 2 | Janna | K-Means Clustering |
| 3 | Mariam | Graph Algorithms (BFS & Degree Centrality) |
| 4 | Badr | Monte Carlo (Sequential & Multi-Core) |
| 5 | Amir | Monte Carlo (Distributed) |
| 6 | Mohammed | Monitoring, Load Balancing & Scalability |
| 7 | Basmala Elsayed | Fault Tolerance |
| 8 | Mohamed Magdy | PageRank |
| 9 | Tasneem | Graphical User Interface (GUI) |
| 10 | Basmala Nagdy | Results Charts & Visualization |

---

<div align="center">

**Together, We Build Distributed Solutions! ⚡**

</div>
