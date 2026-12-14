```mermaid
flowchart LR
    DS[Benchmark Dataset] --> PA[Instance Parser]
    PA --> CTRL[Solver Controller]
    UP[User Parameters] --> CTRL

    subgraph Solvers["Optimization Solvers"]
        BT[Backtracking]
        GA[Genetic Algorithm]
        MA[Memetic Algorithm]
    end

    CTRL --> BT
    CTRL --> GA
    CTRL --> MA

    BT --> VAL[Schedule Validator]
    GA --> VAL
    MA --> VAL

    VAL --> GUI["GUI & Results<br/>Gantt Chart, Plots & CSV Export"]
```