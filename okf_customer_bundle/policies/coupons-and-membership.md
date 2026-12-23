---
title: "Coupons and Membership Tier Benefits"
status: "stable"
audience: "customer"
stale_after: "2027-06-30"
generated:
  at: "2026-09-20T00:00:00Z"
  by: "agent:shop-curator"
verified:
  at: "2026-09-20T01:00:00Z"
  by: "human:cx-policy-lead"
---
# Coupons and Membership Tier Benefits

1. **Single Coupon Per Order (Non-Stackable)**: Only one cart/category coupon can be applied per checkout. The server automatically calculates the highest eligible discount.
2. **Eligibility Rules**: Every coupon enforces minimum subtotal (`min_order_krw`), optional category restriction (`electronics`, `living`, `beauty`), membership tier (`vip`, `gold`, `silver`), expiration date, and single-use redemption lock per customer.
3. **Zero-Trust Pricing**: Final discount amounts are calculated strictly by the checkout server from verified catalog prices and active wallet coupons.
4. **Coupon Restoration on Return**:
   - Full cancellation or defective/recall return: coupon is restored to the customer wallet.
   - Partial change-of-mind return: used cart coupon is not restored.
