```mermaid
flowchart TD
    A([Start]) --> B[Generate random operation-based population]
    B --> C[Evaluate initial population and record best]
    C --> D{More generations remaining?}

    D -->|No| Q[Decode and validate final best schedule]
    Q --> R([End])

    D -->|Yes| E[Copy elite chromosomes if enabled]
    E --> F{Next generation full?}

    F -->|No| G[Select two parents using configured selection method]
    G --> H{Apply crossover?}
    H -->|Yes| H1[Create child via job-based crossover]
    H -->|No| H2[Copy first parent as child]
    H1 --> I[Apply swap mutation if triggered]
    H2 --> I
    I --> J{Apply tabu search to child?}

    J -->|No| K[Evaluate child and add to next generation]
    K --> F

    J -->|Yes| L[Evaluate child and initialize tabu search]
    L --> M[Generate and sample N5 critical-block neighbors]
    M --> N{Any neighbors found?}
    N -->|No| P[Add best tabu solution to next generation]
    N -->|Yes| O[Move to best allowed neighbor, update tabu list and best]
    O --> S{More tabu iterations remaining?}
    S -->|Yes| M
    S -->|No| P
    P --> F

    F -->|Yes| T[Replace population and update overall best]
    T --> D
```