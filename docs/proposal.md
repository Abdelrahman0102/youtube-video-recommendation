# Project Proposal (Phase 1)

## Project Title

Short-Video Recommendation System with Apache Spark

## Team

| # | Name | Student ID |
|---|---|---|
| 1 | Mohamed Ismail Helmy | 692400216 |
| 2 | Abdelrahman Adel Ismail | 692400286 |
| 3 | Omar Ali Sayed | 692400292 |
| 4 | Youana Essam Ramzy | 692500298 |
| 5 | Sandy Atef Ishak | 692400262 |
| 6 | Karen Sameh Hanna | 692400207 |
| 7 | Marvy Sameh Ibrahem | 69400777 |

## Problem

Short-video apps have thousands of videos, but each user only watches a few of them.
We want to choose, for each user, the videos they are most likely to engage with,
based on their past interactions, their profile and the video features.

## Dataset

| Item | Value |
|---|---|
| Name | KuaiRand-Pure |
| Origin | Kuaishou short-video app |
| Website | https://kuairand.com/ |
| Download | https://zenodo.org/records/10439422 |
| Mirror (Kaggle) | https://www.kaggle.com/datasets/rajandasguptaml/kuairand-pure-unbiased-recommendation-logs |
| License | CC BY-SA 4.0 |
| Size | 6 CSV files, about 194 MB |
| Interactions | 2,622,668 |
| Users | 27,285 |
| Videos | 7,583 |
| Period | April 9 to May 8, 2022 |

## Short Description

The data records every time a video was shown to a user and how the user reacted:
whether they clicked it, how long they watched, and whether they liked, followed or commented.
It also includes user features (activity level, followers, account age) and video features
(length, category, statistics).
Part of the interactions come from randomly exposed videos, which gives a fair test for the model.

## Plan

1. **Data collection:** download the data, document the source and save it as Parquet.
2. **Cleaning:** handle missing and invalid values with PySpark.
3. **Exploratory analysis:** interaction patterns by time, user type and video type.
4. **Model:** a recommendation model with Spark MLlib, evaluated with AUC, accuracy and ranking metrics (NDCG@10).
5. **Dashboard:** a Streamlit dashboard with KPIs, charts, filters and model results.

## Reference

Gao, C., Li, S., Zhang, Y., Chen, J., Li, B., Lei, W., Jiang, P., & He, X. (2022).
KuaiRand: An Unbiased Sequential Recommendation Dataset with Randomly Exposed Videos.
CIKM '22. https://doi.org/10.1145/3511808.3557624
