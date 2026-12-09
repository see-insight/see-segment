---
title: 'Integrating StackGP into SEE-Segment'
authors:
  - name: James McAlvey
    affiliation: '1'
affiliations:
  - name: Michigan State University
    index: 1
---

# Summary

SEE-Segment (Simple Evolutionary Exploration) is a Python library that uses evolutionary algorithms to identify effective image segmentation algorithms and their parameters based on example segmentations. This project investigates replacing DEAP with StackGP to improve the maintainability, usability, and efficiency of the existing software.

# Statement of need

Image segmentation is an important part of many scientific image analysis workflows. However, manually identifying an appropriate segmentation algorithm and optimizing its parameters can be time-consuming. SEE-Segment automates this process, reducing the amount of time researchers need to spend developing customized segmentation workflows.

**[ADD: A specific example of a research application that would benefit from SEE-Segment.]**

# State of the field

The existing implementation of SEE-Segment uses DEAP, a general-purpose evolutionary computation library in Python. StackGP is an alternative library that uses stack-based genetic programming and has previously been used for symbolic regression and active learning. This project explores extending its application to image segmentation.

**[ADD: Why StackGP was initially expected to be more efficient than DEAP, particularly any architectural differences that motivated this decision.]**

# Software design

The current implementation uses the existing SEE segmentors as inputs to StackGP and evaluates the resulting segmentation masks against a ground truth mask using the existing SEE fitness function. This allows us to investigate StackGP without rewriting the existing segmentation algorithms.

**[ADD: A brief description of how the genetic programming workflow is configured, including the available segmentors and how candidate solutions are generated and evaluated.]**

An initial benchmark showed that the old implementation with DEAP was substantially faster than the new implementation with StackGP, with runtimes of roughly 30 seconds and 8 minutes, respectively. Both implementations produced visually similar segmentation masks, although the results varied between runs. Because the difference in runtime is so significant, I suspect that there is either an issue with the current implementation or an optimization that SEE uses that we haven't implemented with StackGP.

**[ADD: Benchmark parameters, hardware, and quantitative segmentation fitness scores for both implementations. A figure comparing the original image, ground truth, and generated masks would also be useful.]**

# Research impact

The current implementation demonstrates the feasibility of using StackGP with the existing SEE segmentors. The example notebook, README, and environment file provide a starting point for future developers to reproduce and extend this work. Future work will focus on identifying performance bottlenecks, implementing pre- and post-processors, and fully integrating StackGP into SEE-Segment.

**[ADD: A direct link to the example notebook or your project repository.]**

# Project evolution and lessons learned

My initial goal was to fully replace DEAP with StackGP. However, as the semester progressed, I realized that modifying an existing software library was significantly more difficult than I had anticipated, so I adjusted my goal to developing a functional example notebook. Meeting with Nate helped me better understand StackGP and how it could be adapted to our project. I also learned the importance of benchmarking rather than assuming that a new implementation will be more efficient. Receiving a code review from Dirk helped me recognize the importance of writing readable and reusable code when contributing to a long-term research project.

## Modeling Intro

Module 1 Reflection: I learned about turning scripts into functions and functions into libraries. Modular coding will make it easier to isolate and replace individual components of SEE-Segment. This will also be helpful if we eventually implement an option to switch between different genetic programming libraries without duplicating code.

## Analytical Modeling

Module 2 Reflection: This assignment was particularly helpful for my project because of the hands-on practice with StackGP. I learned how to set up the genetic programming process and explore how changing its parameters affected the outputs. I was also interested in understanding how genetic programming could be applied to both symbolic regression and image segmentation.

## Physical Modeling

Module 3 Reflection: This module was particularly interesting to me because I did FEM simulations during a previous internship. An important step before trusting a physical model is validating its results against experimental observations. Similarly, I can evaluate my segmentation workflow by comparing its outputs to ground truth segmentations.

## Data-Driven Modeling

Module 4 Reflection: Across the array tasks, everything was the same except for the search seed. This ensured that each task used the same training data while exploring the search space differently. The selected pipeline achieved a balanced accuracy of 1.000 on the held-out test set. Ranking pipelines by their final test scores would have resulted in data leakage.

To reproduce this workflow, a future teammate would need the labeled input data, run JSONs, and array summary, which contains the search parameters and software versions.

I think the hardest part of this workflow was robustness, as many TPOT iterations failed due to mismatches between preprocessors and classifiers. Although the workflow continued running and produced good results, these failed iterations reduced how much of the search space we covered. This is also relevant to my research project, where the efficiency of the genetic programming search is an important consideration.

# AI usage disclosure

Generative AI, primarily ChatGPT, was used to assist with code development, debugging, documentation, and editing this manuscript.

**[ADD: A sentence explaining how you verified AI-generated code and information.]**

# Acknowledgements

I would like to thank Dirk Colbry for his guidance and code review, Nate for his assistance with StackGP and for providing an example notebook, and the Michigan State University VIP program for providing the opportunity to work on this project.

**[ADD: Nate's full name and any applicable funding sources.]**

# References

SEE-Segment. https://github.com/see-insight/see-segment

StackGP. https://github.com/hoolagans/StackGP

Fortin, F. A., De Rainville, F. M., Gardner, M. A., Parizeau, M., & Gagné, C. (2012). DEAP: Evolutionary Algorithms Made Easy. Journal of Machine Learning Research, 13, 2171–2175. https://www.jmlr.org/papers/v13/fortin12a.html