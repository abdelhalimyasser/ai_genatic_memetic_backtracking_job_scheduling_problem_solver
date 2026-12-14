```mermaid
   flowchart TD
        A([Start]) --> B[Set initial depth limit]
        B --> C[Reset empty schedule for search round]
        C --> D{Time limit exceeded?}
  
        D -->|Yes| O[Build and validate final best schedule]
        D -->|No| E{Depth limit or full schedule reached?}
  
        E -->|No| G{Lower bound cannot beat best?}
        E -->|Yes| F[Complete schedule greedily and update best]
        F --> L{At root level?} 
  
        G -->|No| H[Find conflict operations ordered by remaining work] 
        G -->|Yes| L
  
	H --> I{Untried conflict operations left?}
        I -->|Yes| J[Schedule operation and recurse deeper] 
        J --> D 
        I -->|No| L
  
	L -->|No| K[Undo last operation and restore state]
        K --> I
        L -->|Yes| M{Full depth or time limit reached?}
  
        M -->|Yes| O
        M -->|No| N[Increase depth limit by increment]
        N --> C
  
        O --> P([End])
 ```