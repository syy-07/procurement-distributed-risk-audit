# Research Positioning

## Relation to the person's field

This prototype connects distributed computing with digital government, government procurement, and supply-chain analytics. Public procurement records are often organized across agencies, regions, departments, or platform modules. That structure creates a natural setting for studying distributed analytical methods.

The project focuses on procurement risk scoring rather than a broad public-sector platform. It uses procurement-specific features such as procedure type, bidder competition, contract value, supplier history, and contract modifications.

## Practical relevance

Government procurement and supply-chain monitoring often require comparing patterns across multiple administrative units. A centralized model can be convenient, but it may hide local differences across regions or agencies. A distributed approach allows the prototype to ask whether local models can contribute to a shared risk signal while still respecting the idea that data may originate from separate nodes.

The problem is practical because procurement analysts often need ranked records for further review, not just aggregate statistics. The prototype therefore evaluates classification and ranking-oriented metrics such as F1, ROC-AUC, and average precision.

## Demonstration of technical implementation ability

The repository demonstrates the ability to translate a research idea into a working technical artifact by including:

- A reproducible synthetic data generator.
- A clearly defined baseline method.
- A centralized comparison model.
- An improved distributed-learning model.
- Evaluation metrics and visual output.
- Modular Python code with consistent file paths.
- Documentation of methodology, limitations, and research positioning.
- A simple test suite.

The implementation is intentionally small enough to run on a laptop while still showing a complete research workflow: data generation, preprocessing, modeling, evaluation, visualization, and documentation.

## Scope control

This is not a broad industry solution and does not claim real-world deployment impact. It is a focused applied analytics prototype for experimenting with distributed procurement risk scoring under controlled synthetic conditions.
