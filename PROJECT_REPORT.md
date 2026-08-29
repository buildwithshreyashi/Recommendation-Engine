# Project Report: AI Internship Recommendation Engine

**Task ID:** AI-SS-002
**Company:** Data Alcott Systems
**Domain:** Student Support & Internship Management — Recommendation Systems
**Author:** Shreyashi Khansali

---

## 1. Introduction

The goal of this project is to build a recommendation engine that suggests suitable internships to students based on their skills, domain interest, and how similar students have rated internships in the past. This addresses a real problem in internship platforms: helping students discover the most relevant opportunities out of many available options, without manually browsing every listing.

## 2. Approach

Three recommendation strategies were implemented:

### 2.1 Collaborative Filtering (User-Based)
This method assumes that students with similar rating patterns will likely enjoy similar internships. For a given student, the system:
1. Builds a user–item matrix of student ratings for internships.
2. Calculates cosine similarity between the target student and all other students.
3. Finds internships that similar students rated highly but the target student has not yet rated.
4. Recommends the top-N such internships, ranked by average predicted rating.

### 2.2 Content-Based Filtering
This method matches a student's own skill set against each internship's required skills, independent of other students' behavior:
1. Combines each internship's required skills and domain into a single text string.
2. Uses **TF-IDF vectorization** to convert this text into numerical vectors.
3. Computes cosine similarity between the student's skill profile and each internship's vector.
4. Recommends the top-N most similar internships.

### 2.3 Hybrid Recommendation
Combines both approaches using a weighted score:
- 60% weight to Collaborative Filtering
- 40% weight to Content-Based Filtering

This balances "what similar people liked" with "what actually matches your skills," reducing the weaknesses of relying on either method alone.

## 3. Evaluation Methodology

To measure recommendation quality (as required by the task's learning objectives), the ratings dataset was split into a training set (70%) and a test set (30%). Three metrics were computed:

- **RMSE (Root Mean Squared Error):** Measures how far predicted ratings are from actual ratings held out in the test set. Lower is better.
- **Precision@K:** Of the top-K internships recommended to a student, what fraction were internships that student actually rated highly (≥4) in the test set.
- **Recall@K:** Of all the internships a student rated highly in the test set, what fraction were successfully recommended in their top-K list.

## 4. Results

| Metric | Value |
|---|---|
| RMSE | 1.0 |
| Precision@3 | 0.167 |
| Recall@3 | 0.333 |

## 5. Discussion & Limitations

The sample dataset used in this project is intentionally small (5 students, 5 internships, 9 ratings total), as provided in the starter task template. With so few data points, the train/test split leaves very little data to learn from or evaluate against, which is reflected in the modest precision and recall scores.

This highlights a well-known real-world challenge in recommendation systems: the **cold-start problem** — new users or items with little historical interaction data are inherently hard to recommend for accurately. In a production system with thousands of students and internships and richer rating histories, these metrics would be expected to improve significantly.

## 6. Future Improvements

- Incorporate implicit feedback (e.g., internship views, applications) in addition to explicit ratings.
- Use item-based collaborative filtering as a complement to user-based filtering.
- Experiment with matrix factorization techniques (e.g., SVD) for more robust predictions on sparse data.
- Build a simple web interface (Flask/Django) so students could interact with the recommender directly, as suggested in the task's bonus features.

## 7. Conclusion

This project successfully implements and evaluates three internship recommendation strategies — collaborative filtering, content-based filtering, and a hybrid approach — along with a proper evaluation framework using RMSE, Precision@K, and Recall@K. While the sample dataset is small, the same pipeline would scale directly to a larger, real-world dataset of students and internships.
