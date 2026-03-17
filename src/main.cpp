#include <iostream>
#include <vector>
#include <unordered_map>
#include <cmath>
#include <sstream>
#include <iomanip>
#include <algorithm>
#include <queue>
#include <mutex>
using namespace std;

using UserItemMap = unordered_map<int, unordered_map<int, double>>;
using ItemUserMap = unordered_map<int, unordered_map<int, double>>;
using Ratings = unordered_map<int, double>;

unordered_map<int, unordered_map<int, double>> userSimilarityCache;
unordered_map<int, unordered_map<int, double>> itemSimilarityCache;
mutex cacheMutex;

double calculateMean(const Ratings& ratings) {
    if (ratings.empty()) return 0.0;
    double sum = 0.0;
    for (const auto& entry : ratings) {
        sum += entry.second;
    }
    return sum / ratings.size();
}

double cosineSimilarity(const Ratings& ratings1, const Ratings& ratings2, double mean1 = 0.0, double mean2 = 0.0) {
    double dotProduct = 0.0, normA = 0.0, normB = 0.0;

    for (const auto& entry : ratings1) {
        int item = entry.first;
        double rating1 = entry.second - mean1;
        if (ratings2.count(item)) {
            double rating2 = ratings2.at(item) - mean2;
            dotProduct += rating1 * rating2;
        }
        normA += rating1 * rating1;
    }

    for (const auto& entry : ratings2) {
        double rating2 = entry.second - mean2;
        normB += rating2 * rating2;
    }

    if (normA == 0.0 || normB == 0.0) return 0.0;
    return dotProduct / (sqrt(normA) * sqrt(normB));
}

double pearsonCorrelation(const Ratings& ratings1, const Ratings& ratings2, double mean1, double mean2) {
    double numerator = 0.0, denom1 = 0.0, denom2 = 0.0;

    for (const auto& entry : ratings1) {
        int item = entry.first;
        if (ratings2.count(item)) {
            double diff1 = ratings1.at(item) - mean1;
            double diff2 = ratings2.at(item) - mean2;
            numerator += diff1 * diff2;
            denom1 += diff1 * diff1;
            denom2 += diff2 * diff2;
        }
    }

    if (denom1 == 0.0 || denom2 == 0.0) return 0.0;
    return numerator / sqrt(denom1 * denom2);
}

double blendedSimilarity(const Ratings& ratings1, const Ratings& ratings2, double mean1, double mean2) {
    double cosineSim = cosineSimilarity(ratings1, ratings2, mean1, mean2);
    double pearsonSim = pearsonCorrelation(ratings1, ratings2, mean1, mean2);

    const double weightCosine = 0.5;
    const double weightPearson = 0.5;

    return (weightCosine * cosineSim) + (weightPearson * pearsonSim);
}

double calculateSparsity(const UserItemMap& trainData, int numUsers, int numItems) {
    int observedEntries = 0;

    
    for (const auto& user : trainData) {
        observedEntries += user.second.size();
    }

    int totalEntries = numUsers * numItems;
    if (totalEntries == 0) return 1.0; 

    return 1.0 - (static_cast<double>(observedEntries) / totalEntries);
}

int adjustKBasedOnSparsity(double sparsity, int baseK) {
    if (sparsity > 0.8) { 
        return baseK * 2; 
    } else if (sparsity < 0.2) { 
        return baseK / 2; 
    } else {
        return baseK; 
    }
}

unordered_map<int, double> precomputeMeans(const UserItemMap& data) {
    unordered_map<int, double> means;
    for (const auto& entry : data) {
        means[entry.first] = calculateMean(entry.second);
    }
    return means;
}

inline double getUserSimilarity(int user1, int user2, const UserItemMap& trainData, const unordered_map<int, double>& userMeans) {
    lock_guard<mutex> lock(cacheMutex);
    if (userSimilarityCache[user1].count(user2)) {
        return userSimilarityCache[user1][user2];
    }
    double similarity = blendedSimilarity(trainData.at(user1), trainData.at(user2), userMeans.at(user1), userMeans.at(user2));
    userSimilarityCache[user1][user2] = similarity;
    userSimilarityCache[user2][user1] = similarity;
    return similarity;
}

inline double getItemSimilarity(int item1, int item2, const ItemUserMap& itemData) {
    lock_guard<mutex> lock(cacheMutex);
    if (itemSimilarityCache[item1].count(item2)) {
        return itemSimilarityCache[item1][item2];
    }
    double similarity = blendedSimilarity(itemData.at(item1), itemData.at(item2), 0.0, 0.0);
    itemSimilarityCache[item1][item2] = similarity;
    itemSimilarityCache[item2][item1] = similarity;
    return similarity;
}

double predictWithUBCF(int user, int item, const UserItemMap& trainData, const unordered_map<int, double>& userMeans,
                       double globalMean, int maxK) {
    if (!trainData.count(user)) return globalMean;

    double userMean = userMeans.at(user);
    priority_queue<pair<double, int>, vector<pair<double, int>>, greater<pair<double, int>>> pq;

    for (const auto& neighbor : trainData) {
        int neighborID = neighbor.first;
        if (neighborID != user && neighbor.second.count(item)) {
            double similarity = getUserSimilarity(user, neighborID, trainData, userMeans);

            if (similarity > 0.0) {
                pq.push({similarity, neighborID});
                if (pq.size() > static_cast<size_t>(maxK)) pq.pop();
            }
        }
    }

    if (pq.empty()) return userMean;

    double weightedSum = 0.0, similaritySum = 0.0;

    while (!pq.empty()) {
        auto topElement = pq.top();
        double similarity = topElement.first;
        int neighborID = topElement.second;
        pq.pop();
        weightedSum += similarity * (trainData.at(neighborID).at(item) - userMeans.at(neighborID));
        similaritySum += abs(similarity);
    }

    return similaritySum > 0 ? userMean + (weightedSum / similaritySum) : userMean;
}

double predictWithIBCF(int user, int item, const UserItemMap& trainData, const ItemUserMap& itemData,
                       int maxK) {
    if (!itemData.count(item)) return 0.0;

    priority_queue<pair<double, int>, vector<pair<double, int>>, greater<pair<double, int>>> pq;

    for (const auto& ratedItem : trainData.at(user)) {
        int ratedItemID = ratedItem.first;
        double similarity = getItemSimilarity(item, ratedItemID, itemData);
        if (similarity > 0.0) {
            pq.push({similarity, ratedItemID});
            if (pq.size() > static_cast<size_t>(maxK)) pq.pop();
        }
    }

    if (pq.empty()) return 0.0;

    double weightedSum = 0.0, similaritySum = 0.0;

    while (!pq.empty()) {
        auto topElement = pq.top();
        double similarity = topElement.first;
        int ratedItemID = topElement.second;
        pq.pop();
        weightedSum += similarity * trainData.at(user).at(ratedItemID);
        similaritySum += abs(similarity);
    }

    return similaritySum > 0 ? weightedSum / similaritySum : 0.0;
}

int main() {
    UserItemMap trainData;
    ItemUserMap itemData;
    vector<pair<int, int>> testData;

    string line;
    bool isTrain = true;

    while (getline(cin, line)) {
        if (line == "train dataset") {
            isTrain = true;
        } else if (line == "test dataset") {
            isTrain = false;
        } else {
            stringstream ss(line);
            int user, item;
            double rating;
            if (isTrain) {
                ss >> user >> item >> rating;
                trainData[user][item] = rating;
                itemData[item][user] = rating;
            } else {
                ss >> user >> item;
                testData.emplace_back(user, item);
            }
        }
    }

    int numUsers = trainData.size();
    int numItems = itemData.size();
    double sparsity = calculateSparsity(trainData, numUsers, numItems);
    int baseK = 10;
    int dynamicK = adjustKBasedOnSparsity(sparsity, baseK);

    double globalMean = calculateMean(precomputeMeans(trainData));
    unordered_map<int, double> userMeans = precomputeMeans(trainData);

    for (const auto& testCase : testData) {
        int user = testCase.first;
        int item = testCase.second;

        if (trainData.count(user)) {
            double prediction = predictWithUBCF(user, item, trainData, userMeans, globalMean, dynamicK);
            if (prediction == 0.0) {
                prediction = predictWithIBCF(user, item, trainData, itemData, dynamicK);
            }
            cout << fixed << setprecision(1) << prediction << endl;
        } else {
            cout << fixed << setprecision(1) << globalMean << endl;
        }
    }

    return 0;
}
