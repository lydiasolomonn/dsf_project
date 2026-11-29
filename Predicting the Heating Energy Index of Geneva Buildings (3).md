# Predicting the Heating Energy Index of Geneva Buildings
Group 7 - Jenny Braunstorfer, Anastasija Stirbanovic, Lydia Kristina Solomon, Kangyue Wang, Elisa Stepanski

In the canton of Geneva, building owners must declare each year how much energy their building uses for heating. The canton converts this into a heating energy index (IDC, in MJ per m² per year), and owners whose buildings exceed 450 on a 3-year average must take improvement measures. So far, this duty applies to larger buildings; for small houses the declaration is still voluntary and is planned to become mandatory later. As a result, the cantonal energy office has no value for roughly 24,000 buildings, most of them small houses. We predict the 3-year average IDC of a building from characteristics that are registered for every building: construction period, heating system, energy source, building type, size and municipality. The model is trained on buildings that have already been declared. Its result is a ranking that tells the office in advance which houses are most likely above the threshold, so that it can contact those owners first with information and advice.
## 1. Problem Statement
**Who would use the result, and for which decision?** The cantonal energy office of Geneva (OCEN) uses the heating energy index (IDC) to decide which owners must act: above 450 MJ/m² per year (3-year average) an audit and improvement measures are required, above 800 a renovation ([ge.ch](https://www.ge.ch/connaitre-consommation-energie-batiment-idc/que-faire-resultat-idc-votre-immeuble)). For about 24,000 buildings the office has no value. Most are small houses, for which the declaration is still voluntary ([ge.ch](https://www.ge.ch/connaitre-consommation-energie-batiment-idc/proprietaires-villas-petits-immeubles-habitation)). The office wants to know in advance which houses are likely to use too much heating energy once the obligation starts, so it can reach out to those owners first with information and advice. Its capacity is limited, so it must decide where to start.

**What should improve, and how would we measure it?** Information and advice should first reach the owners whose houses are most likely above the threshold. Among the top 10% and 20% of buildings ranked by the model, we measure the share that truly exceeds 450 and the share of all such buildings captured, and compare with the baselines.

**What will the model predict, for which unit, at what moment, with what information?** Target: the 3-year average IDC of a building in MJ/m² per year, the value the law uses. Unit: one building (federal building number EGID). Cutoff: when the office plans its outreach, before the obligation starts and before the building has declared. Information: only characteristics from the federal building register, which exist for every building. We do not use a building's earlier IDC values, because they do not exist for the buildings concerned.

**What can the result not tell the decision-maker?**

- The exact consumption of one building. Occupant behaviour is in no register and values vary from year to year. The result is a ranking, not a replacement for the declaration.

- Whether a renovation or a new heating system would lower consumption. That is a causal question and out of scope.

- How undeclared buildings really behave. They are mostly single-family houses, the declared ones mostly apartment blocks, and the small houses in our data declared voluntarily: a selected sample.

- Register entries can be outdated, and thresholds and heating systems change over time.
## 2. Data
**Sources.** Four datasets, all linked by the federal building number (EGID).

| Dataset | Publisher | Role |
| --- | --- | --- |
| [IDC des bâtiments](https://ckan.opendata.swiss/perma/SCANE_INDICE_MOYENNES_3_ANS@canton-geneve) | Canton of Geneva | Target |
| [Federal Register of Buildings and Dwellings](https://www.housing-stat.ch/__publicdata), canton GE | Federal Statistical Office | Features |
| [Buildings and central boilers](https://sitg.ge.ch/donnees/scane-relation-bati-chaudiere) | Canton of Geneva | Grouping for the split |
| [Declaration status per building](https://ckan.opendata.swiss/en/perma/OCEN_ETAT_IDC_PUBLIC@canton-geneve) | Canton of Geneva | Identifies buildings without a value |
**Observations, time span and type.** 249,398 building-year records for 21,206 buildings, mainly 2011–2026. We keep one value per building, the latest 3-year average from 2023 onwards, because several values of one building are near-copies. After merging: 16,376 buildings. Cross-section.

**Target variable.** INDICE_MOY3, the average IDC of the last three years (regression). It is the value the law applies the threshold to, and it varies less than a single year. Buildings without three years of data are left out.

**Minimum requirements.** About 1,000 observations required: we have 16,376. 28.4% lie above 450, well above 10%, so no techniques for imbalanced data are needed. 1,527 are houses with one or two dwellings, enough to report them separately.

**Features (8).** Construction period, heating energy source, heating system, building class, ground area, number of floors, number of dwellings, municipality. Excluded: energy quantities and the yearly IDC values (the target is calculated from them) and the heated area (known only with the declaration).

**Existing analyses.** A [University of Geneva paper](https://archive-ouverte.unige.ch/unige:189755) compares climate-correction methods on the IDC database; an [EPFL project](https://ipese-web.epfl.ch/loustau/qbuildings-validation.html) uses it to validate a physical building model. Neither predicts the IDC of undeclared buildings to prioritise them.

**Kaggle.** We checked kaggle.com and found none of our datasets there, and no similar project.
## 3. First Plan
**Split:** by group. Buildings on the same central boiler often have identical IDC values, so they stay together (13,768 groups). About 70% training, 15% validation, 15% test; the test set is used once at the end. We do not split by time, because the model estimates buildings at the same moment, not a future year.

**Baselines:** the training mean; and a simple rule, the mean IDC by construction period and energy source, which an expert could look up.

**Models:** linear regression, ridge and lasso, compared with the baselines and across feature sets.

**Metrics:** mean absolute error in MJ/m² per year; share above 450 in the top 10% and 20%; both also separately for small houses.

**Leakage and sanity checks:** preprocessing fitted on training data only; implausible target values and duplicates removed; one row per building after merging; predictions checked for plausibility and errors by building class; declared and undeclared buildings compared.

**Feedback November 14 (Johannes Binswanger)**

Thank you, this is a clear and well-designed proposal. **You are good to go.** Please work the following points into your plan, and answer them in this document.

**1. Judge your model on the buildings it is meant for.** The office will use your model to rank houses whose owners have not declared yet. But most buildings in your data are declared apartment blocks; only 1,527 are houses with one or two dwellings. If you choose and report your model by its error on all buildings, the apartment blocks dominate the numbers. A model that works well for blocks but poorly for houses would then look good. Here are some ideas:

- **Train on all building** **types**: the blocks can help the model learn. But compute the validation error that you use to **choose between models** on the **houses** in your validation data. Report the **test results** accordingly. Results for all buildings can go next to them.

- **Make sure houses appear in the training, validation and test data in about their overall share**, for example by splitting the boiler groups separately within each building class.

- **With a 15% test set, you have only about 230 houses for testing, and similarly few for validation.** Results on houses will therefore vary a lot by chance. Instead of a single validation set, consider cross-validation on the training data, with folds that keep each boiler group together (deck 08, P1). The test set stays untouched until the end.

- **Even then, your houses declared voluntarily and may differ from the undeclared ones.** Compare the register characteristics of declared and undeclared houses, and say what this means for your result.

**2. Check the dates of your features.** The register shows today’s heating system and energy source, while your target covers earlier years. A building above 450 may already have replaced its heating *because of* that value. Check when the register entries were last updated, and handle buildings whose heating changed after their target period.

**3. Choose the error measure for model selection with the decision in mind.** Linear regression, ridge and lasso are trained by minimizing squared errors, and you plan to report the MAE in MJ/m² per year. Both are fine. But the measure you use to *choose between models* on validation data need not be either of them. Training with one loss and choosing or reporting with another is normal (deck 11; notebook 108b trained with squared errors and reported the MAE).

For your application, we suggest not choosing by raw MAE. The office’s decision is whether a house is above 450:

- An error of 100 for a house at 200 changes nothing. The same error for a house at 420 can move it across the threshold. The MAE counts both the same.

- The MAE is also driven by a few buildings with very high values.

A measure closer to the decision would be, for example, the share of houses above 450 among the model’s top 10% or 20% on the validation data. Another option is to treat the problem as classification (above 450 or not), with logistic regression and the measures of deck 12. Choose one measure before you compare models, say why it fits the outreach decision, and keep reporting the MAE as an easy-to-understand number.

**4. Can your models beat your own expert rule?** Your expert baseline uses the *combination* of construction period and energy source. How will your models represent that combination?

**5. Smaller points:**

- Which buildings are lost in the merge (21,206 → 16,376), and how many of them are houses?

- What is the rule for removing implausible values? Fix it before you look at the test set.

- Why the top 10% and 20%? How many owners can the office contact?

Does this make sense to you?


## Answers to the feedback (Group 7)

**1. Judge the model on the buildings it is meant for**

- **Model choice and reporting on houses.** Every model is trained on the training folds (all buildings, or houses only), but we choose between models and report results by the score on the *houses* in the validation folds. Results for all buildings are shown next to them. Training on houses only turned out to rank houses better than training on all buildings (60.4% vs. 54.5% for ridge, better in 4 of 5 folds), so our final model is ridge trained on houses only.
- **Houses in every part.** We split with `StratifiedGroupKFold`: boiler groups and "twins" (same year, value and floor area) stay together, and every part has the same share of houses (9.2%, about 234 houses per fold, 195 in the test set).
- **Cross-validation instead of one validation set.** The test set (2,117 buildings, 195 houses) was locked away first and used only once at the end. The remaining 12,710 buildings are split into 5 grouped folds. For the final choice we repeated the cross-validation on 5 different splits (25 folds) with a corrected standard error, because one split alone can pick a winner by chance.
- **Declared vs. undeclared houses.** We defined the target group as the 21,377 undeclared houses with one or two dwellings and compared them with the 1,171 declared houses. They are similar in age and size, the main drivers of the index, but use heat pumps and electric heating about three times as often (12% vs. 4%). The model has seen few such houses, so its predictions for them are less reliable, and the share above 450 among undeclared houses is probably lower than in our data. We report this as a limitation.

**2. Dates of the features**

The register's update dates did not help: almost all heating entries were updated in 2024 or 2025, which looks like a bulk update. Instead we compared the energy source directly. We dropped buildings whose energy source changed within their three target years (697 buildings, 65 houses) and buildings whose energy source today differs from the one in their target years (928 buildings, 100 houses). We also checked how much the ranking depends on the heating information: leaving it out changes the hit rate by only −1.7 to +1.3 points, within one standard error.

**3. Error measure for model selection**

Before comparing any models we fixed our selection measure: the share of houses really above 450 among the top 20% of the model's ranking (the hit rate), computed on the validation houses. It matches the office's decision: whom to contact first. Random choice gives about 38%. We also report the top 10% and the MAE in MJ/m² per year as an easy-to-understand number. We tried the classification approach too (logistic regression on "above 450 or not"): it ranks houses as well as the regressions (54.5% vs. 53.6–54.5%), but not better.

**4. Can the models beat the expert rule?**

Yes. The models represent the combination of construction period and energy source with one target-encoded column: the mean index of that combination in the training folds, with small combinations pulled towards the overall mean. In cross-validation, the expert rule alone reaches 45.1%, the models trained on all buildings about 54%, and the final model about 60%. Over the 25 folds the final model is 15.4 ± 4.6 points better than the expert rule, better in 24 of 25 folds. On the small test set the two are close (61.5% vs. 59.0%, one house of difference), which is within chance.

**5. Smaller points**

- **Merge loss:** with our final rules, 21,206 buildings in the heating file become 14,827 buildings (1,366 houses). The largest step is keeping only 3-year averages ending in 2023 or later (−4,619 buildings, of which 2,347 houses); the heating checks remove 697 + 928 more (65 + 100 houses). The full table is in `output/tables/preprocess_merge_loss.csv`.
- **Implausible values:** fixed before looking at the test set: we keep 50–1,500 MJ/m² per year. Lower values point to a wrong floor area, higher ones to data errors (25 buildings removed).
- **Why top 10% and 20%:** they are realistic list lengths for an office with limited staff. In the target group of 21,377 houses, the top 10% means about 2,138 owners and the top 20% about 4,275 owners. Since we don't know the office's exact capacity, we also show a hit-rate curve for every list length, so the office can pick its own.

