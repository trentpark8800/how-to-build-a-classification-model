# Accuracy, Recall, Precision and the F1 Score

When measuring the performance of a binary classification model we deal with 4 values:

1. True positives $TP$ - Model classified the input as 1 and it actually is in class 1.
2. False positives $FP$ - Model classified the input as 1, but it actually is a class 0.
3. True Negatives $TN$ - Model classified the input as 0, and it actually is in class 0.
4. False Negatives $FN$ - Model classified the the input as 0, but it actually is in class 1

*This assumes the positive class is labelled 1 and the negative class is labelled 0*

These are all commonly listed on a Confusion Matrix to show you the value counts of each of these measures.

The classification metrics that follow, are simply combinations of the 4 counts/values.

## Accuracy

Accuracy is the number of correct results the model classified regardless of class:

$$
accuracy = \frac{TP + TN}{TP+TN+FP+FN} = \frac{correct}{total}
$$
Here's the tricky part of classification problems though, imagine you were testing for a disease that occurred in the population 1% of the time. You could hack together a model that simply produced a 0 all the time and you would have an accuracy of 99%. This justified why accuracy is not the only measure we should care about, nonetheless it is useful when you are dealing with a more balanced classification problem.

## Recall

Recall is the ratio of correctly predicted positives and the sum of correctly predicted positives and incorrectly predicted negatives:

$$
recall = \frac{TP}{TP+FN}
$$
So it needs to predict the positive class some of the time, and is penalised when you predict a negative but it's actually a positive. I.e. It's basically 'out of the positive class, how many did you get right?'.
This is useful, because in our imbalanced example this counteracts the accuracy problem, however, it now swings to the other side and favours a model that only predicts positive, then we would get a perfect recall score. Why call it recall? I guess it's 'how many positive cases can you remember?'.

## Precision

Precision is the ratio of predictions of the positive class that are correct and the sum of every time the model predicted the positive class:

$$
precision = \frac{TP}{TP + FP}
$$
So this works to counteract just predicting positive all the time, since the model is penalised for predicting positive when the actual class is negative. However, I can still hack this metric, it does not care about false negatives, so I could bias slightly toward predicting positive less, i.e. imagine I just predicted 1 positive classification and got it right, I would then have perfect precision.

## So What?

Well, each metric has its strengths and weakness, this depends on the data you are dealing with. For a balanced dataset, the accuracy is going to be a good measure. However, for imbalanced datasets, the metrics should be considered together.

## But What About Multi-Class Problems?

That's a good question, imagine a classification with 3 classes, class1, class2 and class3. Well, multi-class problems tend to be hard, so we reduce them to binary classification by analysing each class and 'not'-class.

For example,
* Accuracy is easy to extend to multiple classes because you are only concerned with correct and incorrect classifications.
* Precision and recall can be quoted for each class, so basically take class1, then consider all the counts outside of class 1 as a class called not-class1 (i.e. the combination of class2 and class3) so that you reduce the problem into binary classification.

In simple terms, an F1 score is the harmonic mean of the precision and recall of a classification model (See [[Accuracy, Recall and Precision]]).

We do this to deal with the biases of recall and precision being taken separately. You may think, "okay, that makes sense, but why do I need a 'harmonic' mean, why not just take the mean (average) of precision and recall?"

Good point, let's try that:

$$ \begin{aligned}
\text{Average Score} &= \frac{\text{precision} + \text{recall}}{2} \\ &= \frac{\text{precision}[\text{true pos}/\text{predicted pos}] + \text{recall}[\text{true pos}/\text{actual pos}]}{2}
\end{aligned} $$

Notice that while this arithmetic mean is mathematically valid, it treats precision and recall as if they're directly comparable measurements. But they're not quite - precision is measured as "true positives per predicted positive," while recall is measured as "true positives per actual positive." They're measured against different reference sets (different denominators), yet they share something in common: **they are both rates dealing with true positives**.

## The Harmonic Mean Solution

The harmonic mean is the mathematically correct way to average rates when they share a common numerator but have different denominators. Its definition is:

$$ H(x_{1},x_{2},\ldots ,x_{n})={\frac {n}{\displaystyle {\frac {1}{x_{1}}}+{\frac {1}{x_{2}}}+\cdots +{\frac {1}{x_{n}}}}}={\frac {n}{\displaystyle \sum _{i=1}^{n}{\frac {1}{x_{i}}}}} $$

Where $n$ is your number of values and the $x_i$ values are the rates themselves.

For the F1 score with precision and recall:

$$ F_1 = \frac{2}{\frac{1}{\text{precision}} + \frac{1}{\text{recall}}} = \frac{2 \cdot \text{precision} \cdot \text{recall}}{\text{precision} + \text{recall}} $$

## Why Does This Work?

The key insight is that when we invert precision and recall, we transform them into a common measurement space:

$$ \begin{aligned}
\frac{1}{\text{precision}} &= \frac{TP + FP}{TP} = 1 + \frac{FP}{TP} \\ \frac{1}{\text{recall}} &= \frac{TP + FN}{TP} = 1 + \frac{FN}{TP} \end{aligned} $$

Now both expressions are **measured in the true positive space** - they both express error rates "per true positive." Specifically:

- $FP/TP$ tells us how many false positives we get per correct prediction
- $FN/TP$ tells us how many false negatives we get per correct prediction

The harmonic mean essentially:

1. **Inverts** to put both metrics in the same measurement space (errors per TP)
2. **Averages** these error rates
3. **Inverts back** to give us a score where closer to 1 is better and closer to 0 is worse

This process correctly accounts for the different denominators in precision and recall, giving us an average that respects both constraints equally.

## Why This Matters

The harmonic mean heavily penalizes imbalanced values. Consider:

**Scenario A:** Precision = 1.0, Recall = 0.5

- Arithmetic mean = 0.75
- F1 score = 0.67

**Scenario B:** Precision = 0.75, Recall = 0.75

- Arithmetic mean = 0.75
- F1 score = 0.75

The arithmetic mean treats both scenarios as equally good, but Scenario B is clearly better - you have balanced performance across both metrics. The F1 score correctly reflects that a model with one metric significantly lower than the other isn't as good as one with balanced metrics.

This is important because you can trivially achieve high precision OR high recall:

- Predict everything as positive: Recall = 1.0, but Precision ≈ 0
- Predict only your most confident positive: Precision ≈ 1.0, but Recall ≈ 0

The F1 score forces you to care about **both** simultaneously by being the mathematically correct way to average these two rates.

## References

* [Google Developers Course](https://developers.google.com/machine-learning/crash-course/classification/accuracy-precision-recall)
* [Wikipedia Article](https://en.wikipedia.org/wiki/F-score)