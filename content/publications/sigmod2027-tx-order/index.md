---
title: "Transaction Order Under Attack: Benchmarking MEV in DAG-based BFT Consensus Protocols"

# Authors
authors:
  - Iliya Mirzaei
  - Zichun Cai
  - Chenyuan Wu
  - Mohammad Javad Amiri

date: '2026-12-10T00:00:00Z'

# Schedule page publish date (NOT publication's date).
publishDate: '2026-12-10T00:00:00Z'

# Publication type.
# Accepts a single type but formatted as a YAML list (for Hugo requirements).
# Enter a publication type from the CSL standard.
publication_types: ['paper-conference']

# Publication metadata — structured fields used by citation styles and BibTeX export.
publication:
  name: "Proceedings of the ACM on Management of Data (PACMMOD / SIGMOD 2027)"
  short_name: "Proc. ACM Manag. Data (SIGMOD 2027)"
  volume: 4
  issue: 6
  pages: "Article 383 (pp. 1–27)"
  publisher: "Association for Computing Machinery (ACM)"

hugoblox:
  ids:
    doi: 10.1145/3856378

peer_reviewed: true
open_access: false

# Awards, honors, and recognitions. Surfaced as badges on the page and in listings.
# awards:
#   - name: "Best Paper Award"
#     level: winner
#     note: "Top 5 of 8000 submissions"

# Funders and grants. Required by many funders for compliance reporting.
# funding:
#   - funder: "National Science Foundation"
#     grant: "NSF-2401234"

abstract: >-
  Distributed data management systems utilize State Machine Replication (SMR) for fault tolerance, enabling fault-tolerant protocols to maintain safety and liveness despite failures. However, SMR does not prevent maximal extractable value (MEV) attacks where an adversarial proposer manipulates the order of transactions for its own profit. These attacks are particularly pronounced in recently industry-adopted DAG-based consensus protocols, which allow multiple nodes to propose concurrently. Despite their increased exposure to MEV attacks, there is no systematic study of such vulnerabilities. This paper closes this gap by experimentally studying transaction-order manipulation in seven major DAG-based protocols: Narwhal-Tusk, Bullshark, Mysticeti, MEVSUI, AlephBFT, Mahi-Mahi, and Autobahn. We investigate three MEV families: frontrunning, backrunning, and sandwiching, and instantiate them through three DAG-specific attack strategies: fissure, speculative, and sluggish. Our evaluations span various scalability, geo-distribution, offensive, and defensive parameters, together with protocol-specific tuning studies. Results reveal various insights: some protocols exhibit consistent weaknesses, whereas others exhibit selective attack surfaces. Our findings indicate that MEV exposure is not simply a byproduct of using DAGs but depends on each protocol's architectural design choices in block construction, dependency propagation, leader selection, and total ordering.

# Summary. An optional shortened abstract.
summary: Experimental benchmarking study of MEV (frontrunning, backrunning, sandwiching) across seven major DAG-based BFT consensus protocols in PACMMOD (SIGMOD 2027).

tags:
  - MEV
  - DAG
  - BFT
  - Consensus
  - Benchmarking
  - Blockchain

# Display this page in the Featured widget?
featured: true

# Custom links
links:
  - type: pdf
    url: https://dl.acm.org/doi/epdf/10.1145/3856378
  - type: link
    name: ACM DL
    url: https://dl.acm.org/doi/10.1145/3856378

# Featured image
# To use, add an image named `featured.jpg/png` to your page's folder.
image:
  caption: ''
  focal_point: ''
  preview_only: false

# Associated Projects (optional).
projects: []

# Slides (optional).
slides: ""
---

This paper experimentally benchmarks transaction-order manipulation (MEV) across seven major DAG-based BFT consensus protocols—**Narwhal-Tusk**, **Bullshark**, **Mysticeti**, **MEVSUI**, **AlephBFT**, **Mahi-Mahi**, and **Autobahn**—evaluating three MEV families (**frontrunning**, **backrunning**, and **sandwiching**) via three DAG-specific attack strategies (**fissure**, **speculative**, and **sluggish**).

Published in *Proceedings of the ACM on Management of Data* (Vol. 4, Issue 6, Article No. 383, pp. 1–27, December 2026; SIGMOD 2027). DOI: [10.1145/3856378](https://doi.org/10.1145/3856378).

---

> [!NOTE]
> Click the _Cite_ button to export publication metadata into your reference management software.
