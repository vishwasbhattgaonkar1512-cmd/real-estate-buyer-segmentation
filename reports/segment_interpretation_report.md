# Buyer Segment Interpretation Report

**Dataset:** 2,000 real estate clients (`data/raw/clients.csv`) and 7,315 sold / 1,929 available property listings (`data/raw/properties.csv`)  
**Model:** K-Means (`K=4`, `StandardScaler`, 84 engineered features, Silhouette = `0.1203`, Stability ARI = `0.9083`)

---

## Segment 0: Commercial & Mixed-Use Buyers (Cluster 0)
- **Cluster ID:** `0`
- **Size:** 560 buyers (`28.0%` of total)
- **Main Characteristics:**
  - Average purchase count: `3.57` (median `4.0`)
  - Total sold transaction value: `\$619,252,205.29`
  - Average sold value per buyer: `\$1,105,807.51` (median `\$1,105,206.05`)
  - Average property price: `\$311,641.36` | Average property area: `1,032.26 sqft`
  - Unit mix: `1,312` Apartments, `687` Offices (`34.4%` offices — highest office share across all clusters)
  - Loan applied: `37.68%` | Average satisfaction: `2.85` | Average age: `56.90`
- **Supporting Evidence & Business Meaning:** This segment accounts for `687` of the `1,080` total office purchases (`63.6%`), making it the primary commercial/mixed-use buyer group.
- **Recommended Marketing Strategy:** Target with commercial office inventory, mixed-use developments, and flexible financing packages.
- **Limitations:** Satisfaction score (`2.85`) is the lowest among all clusters, warranting post-sale service review.

---

## Segment 1: High-Value Residential Buyers (Cluster 1)
- **Cluster ID:** `1`
- **Size:** 728 buyers (`36.4%` of total — largest segment)
- **Main Characteristics:**
  - Average purchase count: `3.63` (median `4.0`)
  - Total sold transaction value: `\$1,089,312,376.31` (highest total segment revenue)
  - Average sold value per buyer: `\$1,496,308.21` (median `\$1,481,802.98`)
  - Average property price: `\$416,269.71` (highest per-unit price) | Average property area: `1,366.98 sqft` (largest per-unit area)
  - Unit mix: `2,296` Apartments, `347` Offices
  - Loan applied: `37.91%` | Average satisfaction: `3.11` | Average age: `54.66`
- **Supporting Evidence & Business Meaning:** Buyers in this segment purchase larger, higher-priced units (`\$416.3K` avg, `1,367 sqft` avg) rather than simply buying more units.
- **Recommended Marketing Strategy:** Prioritize premium residential listings, larger floor plans, and dedicated relationship management.
- **Limitations:** Income/net worth is not present in the dataset; "High-Value" refers strictly to observed property transaction values.

---

## Segment 2: High-Frequency Multi-Property Investors (Cluster 2)
- **Cluster ID:** `2`
- **Size:** 48 buyers (`2.4%` of total — niche high-activity segment)
- **Main Characteristics:**
  - Average purchase count: `7.38` (median `7.0` — more than double all other clusters)
  - Total sold transaction value: `\$117,051,892.17`
  - Average sold value per buyer: `\$2,438,581.09` (median `\$2,488,250.95`)
  - Average property price: `\$333,492.79` | Average property area: `1,104.45 sqft`
  - Unit mix: `311` Apartments, `43` Offices
  - Loan applied: `31.25%` (lowest loan rate) | Average satisfaction: `3.50` (highest) | Average age: `63.97`
- **Supporting Evidence & Business Meaning:** Distinguished by repeat transaction volume (`7.38` properties/buyer) and lower reliance on loans (`31.25%`).
- **Recommended Marketing Strategy:** Offer portfolio/bulk-purchase incentives, early access to new tower launches, and VIP account management.
- **Limitations:** Small sample size (`n=48`); metrics are sensitive to individual buyer behavior.

---

## Segment 3: Standard Apartment Buyers (Cluster 3)
- **Cluster ID:** `3`
- **Size:** 664 buyers (`33.2%` of total)
- **Main Characteristics:**
  - Average purchase count: `3.48` (median `3.0`)
  - Total sold transaction value: `\$695,134,487.07`
  - Average sold value per buyer: `\$1,046,889.29` (median `\$1,038,277.24`)
  - Average property price: `\$302,121.61` | Average property area: `1,007.11 sqft`
  - Unit mix: `2,306` Apartments, `3` Offices (`99.9%` apartments)
  - Loan applied: `35.24%` | Average satisfaction: `3.05` | Average age: `54.92`
- **Supporting Evidence & Business Meaning:** Almost exclusively apartment buyers (`2,306` apartments vs `3` offices) with the lowest average unit price (`\$302.1K`) and smallest average area (`1,007.1 sqft`).
- **Recommended Marketing Strategy:** Focus on entry-to-mid-tier apartment listings, digital/website lead nurturing, and streamlined mortgage/loan guidance.
- **Limitations:** High overlap in purchase count with Clusters 0 and 1; primarily separated by unit category (apartment-only).
