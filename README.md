# 17 - Job Shop Scheduling Problem - Team: #77

<img width="130" height="145" alt="capital-university" src="https://github.com/user-attachments/assets/9c54c09a-8d41-4d43-90d2-c283edc93fc2" align="right"/>


**Faculty of Computing and Artificial Intelligence**
**Capital University** *~(Formerly Helwan University)*

**Course:** Intro. to Artificial Intelligence (AI-310)  
**Instructor:** Prof. Amr S. Ghoniem    
**Academic Year:** 2026/2027

<br>


---
## Project and Team Information

**Project Title:** Job Shop Scheduling Problem Solver using Genetic, Memetic, and Backtracking Algorithms<br><br>
**Github Repository:** [https://github.com/abdelhalimyasser/ai_genatic_memetic_backtracking_job_scheduling_problem_solver](https://github.com/abdelhalimyasser/ai_genatic_memetic_backtracking_job_scheduling_problem_solver)

**Team No.:** 77 <br>
**Team Leader:** [<strong>Abdelhalim Yasser</strong>](mailto:abdelhalimyasser@fci.capu.edu.com)<br>
**Team Members:**

|ID         | Name                  | GitHub                                                     | Module |
|-----------|-----------------------|------------------------------------------------------------|--------|
| 212400555 | Abdelhalim Yasser     | [@abdelhalimyasser](https://github.com/abdelhalimyasser)   | - Genetic Module |
| 212401808 | Ali Samy              | [@AliSamy12](https://github.com/Aly-Sami)                  | - Genetic Module |
| 212400844 | Nour Eldeen Shaban    | [@noureldeenshaaban](https://github.com/noureldeenshaaban) | - Backtracking Module |
| 212401898 | Yousef Mohamed        | [@yousefmass](https://github.com/yousefmass)               | - Backtracking Module |
| 212400847 | Norhan Ezzat          | [@nourhan-eg](https://github.com/nourhan-eg)               | - Memetic Module |
| 212401093 | Mariam Mohamed        | [@MaRIam-Mo7amed](https://github.com/MaRIam-Mo7amed)       | - Memetic Module |

---

## 1. Project idea in detail

The project is an intelligent scheduling and optimization platform designed to solve the Job Shop Scheduling Problem (JSSP), a well-known NP-hard combinatorial optimization problem in manufacturing and industrial production environments.

The system aims to minimize the overall production completion time (Makespan) by determining an efficient execution sequence for jobs across multiple machines while satisfying operational precedence and machine capacity constraints.

It implements and compares three optimization approaches:

    1. Backtracking Search: An exact search approach that systematically explores feasible scheduling decisions using constraint checking, iterative deepening, and pruning techniques.

    2. Genetic Algorithm: A population-based evolutionary optimization approach that improves candidate schedules through selection, crossover, mutation, and elitism.

    3. Memetic Algorithm: A hybrid optimization approach combining genetic evolution with local search and Tabu Search to improve candidate solutions.

![alt text](<docs/diagrams/Block Diagram.svg>)


***The system is evaluated using standard Job Shop Scheduling benchmark instances from the OR-Library.***

---

## 2. Main functionalities

1. **Benchmark Dataset Management**
   - Loads standard OR-Library instances from text files.

2. **Multiple Scheduling Algorithms**
   - Provides three different approaches: Genetic Algorithm (GA), Memetic Algorithm (MA), and Backtracking Search.
   - Allows users to select the desired algorithm and configure its parameters before execution.

3. **Configurable Algorithm Parameters**
   - **Genetic Algorithm:** Population size, number of generations, crossover rate, mutation rate, tournament size, elitism count, and optional random seed.
   - **Memetic Algorithm:** All GA parameters, in addition to local search rate, Tabu Search iterations, neighbors per iteration, and tabu tenure.
   - **Backtracking:** Initial search depth, depth increment, and maximum execution time.

4. **Interactive Schedule Visualization**
   - Displays the generated production schedule using an interactive Plotly Gantt chart.
   - Visualizes operations across machines, with different colors representing different jobs.
   - Provides operation details, including job ID, operation ID, machine, start time, end time, and processing duration through chart interactions.
   - Updates the Gantt chart as improved schedules are discovered by the evolutionary algorithms.

5. **Algorithm Convergence Monitoring**
   - Displays live convergence information for GA and MA.
   - Plots the best and average makespan across generations using Matplotlib.
   - Allows users to observe how the population evolves and how solution quality improves during execution.

6. **Performance Evaluation and Validation**
   - Reports the final makespan, execution time, and schedule feasibility status.
   - Validates generated schedules against job precedence and machine capacity constraints.
   - Provides detailed schedule information in tabular form.

7. **Results Export**
   - Exports the generated schedule as a CSV file.
   - Exports the evolutionary algorithms' generation history, including best and average makespan values, as a CSV file.

***Check-out the screenshots in the [`docs/screenshots`](docs/screenshots) folder for a visual overview of the system's functionalities.***

---

## 3. Similar applications in the market

1. **Siemens Opcenter APS**: An enterprise Advanced Planning and Scheduling solution used in manufacturing to optimize production plans, machine utilization, resource allocation, and production sequences.
    - [https://www.siemens.com/en-us/products/opcenter/](https://www.siemens.com/en-us/products/opcenter/)

2. **IBM ILOG CP Optimizer**: An enterprise constraint programming optimization engine designed to solve complex scheduling and resource allocation problems and also used in researching.
    - [https://www.ibm.com/products/ilog-cplex-optimization-studio/cplex-cp-optimizer](https://www.ibm.com/products/ilog-cplex-optimization-studio/cplex-cp-optimizer)

3. **Oracle Fusion Cloud Supply Planning – Production Scheduling**: An enterprise production scheduling solution that generates feasible factory schedules according to production constraints.
    -  [https://docs.oracle.com/en/cloud/saas/supply-chain-and-manufacturing/26d/faips/scp-about-oracle-fusion-cloud-supply-chain-planning.html](https://docs.oracle.com/en/cloud/saas/supply-chain-and-manufacturing/26d/faips/scp-about-oracle-fusion-cloud-supply-chain-planning.html)

4. **PlanetTogether APS**: A commercial production scheduling platform that helps manufacturers create feasible schedules while considering machine capacity, labor, materials, setup times, and changing production priorities.
    - [https://www.planettogether.com/production-scheduling-software](https://www.planettogether.com/production-scheduling-software) 

5. **Google OR-Tools**: An open-source optimization engine build for solving complex optimization problems using OR and linear programming techniques.
    -[https://developers.google.com/optimization/scheduling/job_shop](https://developers.google.com/optimization/scheduling/job_shop)

---

## 4. A literature review of Academic publications (papers) relevant to the idea

#### 1. **Heuristic Approaches for Solving Job-Shop Scheduling Problems**
- ***Sarah M. Nasr***, ***Sahar A. Sallam***, and ***Rizk M. Rizk-Allah***, `ISSN: 1110-1180`, `1, January 2026
   - Used in to learn how to apply the selesction using tournment selection which it provides lower generations with high convergence and diversity , crossover done acording to the Job based operations, mutataion done by Inversion mutation.  

---

#### 2. **ANALYSIS OF SELECTION SCHEMES FOR SOLVING JOB SHOP SCHEDULING PROBLEM USING GENETIC ALGORITHM**
- ***A.Ranjini***, ***B.S.E.Zoraida***, `eISSN: 2319-1163`, ` 11, November 2013`
    - Used in encoding of chromosome appling OBR which is better for preserving the sequences of the opreations, crossover, mutation 

---

#### 3. **An improved tabu search approach for efficient job-shop scheduling**
- **Jin-Rui Qi**, **Jin-Xiang Peng**, **Wen-Jie Ruan**, **Ze-Jian Lei** and **Bao-Lin Zhou**, `DOI: 10.7717/peerj-cs.3598`, 10, February 2026` 
    - learn how to use the mematic algo. using the Tabu Search, and N5 local search algo, it also provides some more advanced topics like using `Lévy flight perturbation mechanism` to give global exploration.
---

#### 4. **A Fast Taboo Search Algorithm for the Job Shop Scheduling Problem**
- **Uffe Gram Christensen**, **Anders Bjerg Pedersen**, **Kim Vejlin**, `21, October 2008`
    - learn how to use the mematic algo. using the Tabu Search, and espacialy N5 local search algo.
> *this paper is a free note for the orginal paper for `Eugeniusz Nowicki` and `Czesław Smutnicki` in `1, June 1996` with `DOI:10.1287/MNSC.42.6.797`


---

#### 5. **Backtracking Techniques for the Job Shop Scheduling Constraint Satisfaction Problem**
- **Norman Sadeh**, **Katia Sycara** and **Yalin Xiong**, `CMU-RI-TR-94-31`, `July 1995`
    - learn how to use the backtracking algo. espacialy `Basic Backtracking`, `Constraint Checking`, `Time Limit / Best-so-far`also get add for the future work the use of `Learning Ordering From Failure`, `Incomplete Backjumping Heuristic`, `Forward Checking`

---

#### 6. **GENETIC ALGORITHM AND LOCAL SEARCH TO SOLVE JOB-SHOP SCHEDULING PROBLEMS**
- ***Inaam Jabbar Kadhim***, ***Shahrul Nizam***, ***Sabira Khatun***, `eISSN:1998-1066`,`17, February 2015`
    -  learn the steps of how to use the genetic algo. and local search and their algo. like the N5 + Tabu

---

## 5. The Dataset Employed

1. [https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/jobshop1.txt](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/jobshop1.txt)
2. [https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/jobshop2.txt](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/jobshop2.txt)

---

## 6. Details  of  the  algorithm/approach  used  and  the  results  of  the experiments

### 1. **Genetic Algorithm (GA)**
- **Description**: Uses a population-based evolutionary approach with selection, crossover, mutation, and elitism to find near-optimal job schedules.
![GA](<docs/diagrams/Genetic Algorithm Flowchart.svg>)

### 2. **Memetic Algorithm (MA)**
- **Description**: Enhances the Genetic Algorithm by applying Tabu Search as a local search method to improve candidate schedules with N5 Neighborhoods.
![MA](<docs/diagrams/Memetic Algorithm Flowchart.svg>)

### 3. **Backtracking Algorithm**
- **Description**: Uses bounded depth-first search with iterative deepening, conflict-based branching, and lower-bound pruning to explore feasible job schedules.
![Backtracking](<docs/diagrams/Backtracking Algorithm Flowchart.svg>)

#### Experimental Setup

The algorithms were evaluated on the standard **`ft10`** Job Shop Scheduling Problem (JSSP) benchmark instance (10 jobs × 10 machines, 100 operations). To account for the stochastic nature of the evolutionary solvers, each stochastic algorithm was executed over **10 independent runs** using `42` random seeds.

### Parameter Configuration

| Algorithm | Key Parameters |
| --- | --- |
| **Backtracking** | Initial Depth: 5, Depth Increment: 3, Time Limit: 10.00 s |
| **Genetic Algorithm (GA)** | Population: 50, Generations: 100, Crossover: 0.80, Mutation: 0.10, Tournament: 3, Elitism: 1 |
| **Memetic Algorithm (MA)** | Same GA parameters + Tabu Search (Local Search Rate: 0.30, Tabu Iterations: 20, Neighbors/Iter: 10, Tabu Tenure: 7) |

---

### Experimental Results

The performance of the three algorithms on the `ft10` instance is summarized below in terms of solution quality (Makespan), stability (Standard Deviation), and computational efficiency (Execution Time) runs on random seed `42`.

| Algorithm | Best Makespan | Worst Makespan | Average Makespan | STD | Execution Time (sec) |
| --- | --- | --- | --- | --- | --- |
| **Backtracking** | 1029 | 1029 | 1029 | 0 | 5.0003 |
| **Genetic Algorithm** | 1007 | 1075 | 1040.2 | 29.76 | 0.9418 |
| **Memetic Algorithm** | 944 | 961 | 952.6 | 6.35 | 16.8785 |

### Check the video below for the results of the experiments and the app running:

<div align="center">
    <video width="820" height="415" src="assets/video/full-run-demo.mp4" title="full demo" controls></video>
</div>

---

## 7. Development platform

1. VS Code
2. Python 3.14
3. PLotly
4. Streamlit

---

## Getting Started

1. Clone the repository
```bash
git clone https://github.com/abdelhalimyasser/ai_genatic_memetic_backtracking_job_scheduling_problem_solver.git
cd ai_genatic_memetic_backtracking_job_scheduling_problem_solver
```
2. Do your work then
```bash
git add .
git commit -m "add your message's" -m "Co-authored-by: `git config user.name` <`git config user.email`>"
```

3. Push your changes
```bash
git push origin main
```

4. Pull the latest changes for the other members  *do this before starting your work*
```bash
git pull origin main
```

5. setup your virtual environment and install the requirements
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

6. Run the application
```bash
python main.py
```

---
<p align="center">
  <strong>FCAI – Capital University ~ (Formerly Helwan University) </strong><br>
  Intro. to Artificial Intelligence · AI-310 · Final Project · 2026/2027<br>
</p>
