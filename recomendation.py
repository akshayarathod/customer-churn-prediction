
def generate_recommendations(
    customer,
    lime_explanation,
    churn_probability,
    high_fee_threshold=15,
    inactive_threshold=15,
    low_watch_threshold=10
):

    reasons = []
    recommendations = []
    offers = []

    monthly_fee = float(
        customer.get("monthly_fee", 0) or 0
    )

    subscription_type = str(
        customer.get("subscription_type", "")
    ).strip().lower()

    last_login_days = float(
        customer.get("last_login_days", 0) or 0
    )

    watch_hours = float(
        customer.get("watch_hours", 0) or 0
    )

    payment_method = str(
        customer.get("payment_method", "")
    ).strip()

    tenure = customer.get("tenure", None)

    # ------------------------------------------
    # 1. HIGH MONTHLY CHARGES
    # ------------------------------------------

    if monthly_fee >= high_fee_threshold:

        reasons.append(
            f"High Monthly Charges: Customer pays {monthly_fee:.2f} per month."
        )

        recommendations.append(
            "Offer a suitable lower-cost subscription plan."
        )

        offers.append(
            "Provide a limited-time discount on the monthly subscription fee."
        )

    # ------------------------------------------
    # 2. BASIC SUBSCRIPTION
    # ------------------------------------------

    if subscription_type == "basic":

        reasons.append(
            "Basic Subscription: Customer is using the Basic plan."
        )

        recommendations.append(
            "Review customer needs and suggest a suitable subscription plan."
        )

        offers.append(
            "Offer a limited-time Standard plan upgrade discount."
        )

    # ------------------------------------------
    # 3. SHORT TENURE
    # ------------------------------------------

    if tenure is not None and float(tenure) <= 3:

        reasons.append(
            f"Short Tenure: Customer has been subscribed for {tenure} months."
        )

        recommendations.append(
            "Provide onboarding support and introduce useful Netflix features."
        )

        offers.append(
            "Provide a welcome loyalty reward to encourage continued subscription."
        )

    # ------------------------------------------
    # 4. LONG INACTIVITY
    # ------------------------------------------

    if last_login_days >= inactive_threshold:

        reasons.append(
            f"Long Inactivity: Customer has not logged in for {last_login_days:.0f} days."
        )

        recommendations.append(
            "Send a personalized re-engagement notification."
        )

        offers.append(
            "Offer a personalized return-customer promotion."
        )

    # ------------------------------------------
    # 5. LOW WATCH HOURS
    # ------------------------------------------

    if watch_hours <= low_watch_threshold:

        reasons.append(
            f"Low Engagement: Customer has watched only {watch_hours:.1f} hours."
        )

        recommendations.append(
            "Recommend movies and shows based on the customer's interests."
        )

        offers.append(
            "Provide personalized content recommendations."
        )

    # ------------------------------------------
    # 6. LIME-BASED POSITIVE CONTRIBUTIONS
    # ------------------------------------------

    positive_features = [
        feature
        for feature, contribution in lime_explanation
        if contribution > 0
    ]

    if positive_features:

        reasons.append(
            "LIME identified features that push this prediction toward churn."
        )

        recommendations.append(
            "Review the positive LIME contributions and investigate the customer's needs."
        )

    # ------------------------------------------
    # 7. PAYMENT METHOD INFORMATION
    # ------------------------------------------

    if payment_method:

        recommendations.append(
            f"Monitor payment experience for the customer's {payment_method} payment method."
        )

    # ------------------------------------------
    # 8. REMOVE DUPLICATE ITEMS
    # ------------------------------------------

    reasons = list(dict.fromkeys(reasons))

    recommendations = list(
        dict.fromkeys(recommendations)
    )

    offers = list(dict.fromkeys(offers))

    # ------------------------------------------
    # 9. RISK LEVEL
    # ------------------------------------------

    probability_percent = churn_probability * 100

    if churn_probability >= 0.70:

        risk = "High Risk"

    elif churn_probability >= 0.40:

        risk = "Medium Risk"

    else:

        risk = "Low Risk"

    # ------------------------------------------
    # 10. RETURN RESULTS
    # ------------------------------------------

    return {
        "risk": risk,
        "probability": probability_percent,
        "reasons": reasons,
        "recommendations": recommendations,
        "offers": offers
    }
