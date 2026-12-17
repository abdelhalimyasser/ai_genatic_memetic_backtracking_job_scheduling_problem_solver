```mermaid
    flowchart TD
        A([Start]) --> B[Generate random operation-based population]
        B --> C[Evaluate initial population via active decoding]
        C --> D[Record initial best solution]
        D --> E{More generations remaining?}
  
        E -->|No| O[Decode and validate final best schedule]
        O --> P([End])
  
 	E -->|Yes| F[Copy elite chromosomes if enabled]
        F --> G{Next generation full?}
  
        G -->|No| H[Select two parents using configured selection method]
        H --> I{Apply crossover?}
        I -->|Yes| J[Create child via job-based crossover] 
        I -->|No| K[Copy first parent as child]
        J --> L[Apply swap mutation if triggered]
        K --> L 
        L --> M[Evaluate child and add to next generation]
	M --> G
  
        G -->|Yes| N[Replace population and update best solution]
        N --> E
```