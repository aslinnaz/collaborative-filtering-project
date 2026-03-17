# Collaborative Filtering Recommender System in C++

A C++ implementation of a **collaborative filtering recommendation system** that predicts user ratings for items using both:

- **User-Based Collaborative Filtering (UBCF)**
- **Item-Based Collaborative Filtering (IBCF)**

The system combines **Cosine Similarity** and **Pearson Correlation** into a blended similarity score, uses **caching** for performance, and dynamically adjusts the number of neighbors (**K**) based on dataset sparsity.

---

## Overview

This project is designed to predict missing user-item ratings from a training dataset and generate predictions for a test dataset.
This was my first ever project in my degree program, so it might be a bit messy.

It works by:

1. Reading user-item ratings from the training data
2. Measuring similarity between users and items
3. Applying collaborative filtering techniques
4. Predicting ratings for unseen user-item pairs

This makes it a solid foundational project for learning about:

- recommender systems
- collaborative filtering
- similarity metrics
- sparse data handling
- optimization in C++

---

## Features

- **User-Based Collaborative Filtering**
- **Item-Based Collaborative Filtering**
- **Blended similarity metric**
  - Cosine Similarity
  - Pearson Correlation
- **Dynamic K adjustment** based on dataset sparsity
- **Similarity caching** for faster repeated calculations
- **Fallback prediction logic**
- Clean input parsing using standard input
