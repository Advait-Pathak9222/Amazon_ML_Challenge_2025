# Deep Data Profile

## Price Bands
            count   share     mean   median
price_band                                 
<=5         13142  17.523    3.212    3.290
5-10        15622  20.829    7.586    7.500
10-20       19158  25.544   14.809   14.720
20-50       18986  25.315   31.611   29.990
50-100       6199   8.265   68.335   64.990
100-500      1876   2.501  155.012  134.625
>500           17   0.023  857.683  679.920

## Unit Normalization Coverage
                count   share    mean  median
unit_norm                                    
ounce           44028  58.704  21.378  12.990
count           18266  24.355  29.893  18.490
fl oz           11329  15.105  21.080  11.990
none              940   1.253  35.504  14.495
pound             240   0.320  39.927  25.210
gram               39   0.052  15.631  10.990
each               21   0.028  19.566  12.990
packs              12   0.016  44.685  25.790
bottle              9   0.012  13.664  10.590
pack                9   0.012  33.138  13.950
millilitre          9   0.012  27.418  19.990
liters              7   0.009  38.950  24.990
bag                 6   0.008  45.737  39.385
gramm               6   0.008  20.298  17.135
can                 6   0.008   6.942   7.515
fluid ounce(s)      6   0.008   5.609   3.475
kg                  6   0.008  12.382   9.190
jar                 4   0.005   4.561   4.332
k-cups              3   0.004  23.863  21.070
grams               3   0.004  26.027  14.950

## Parsed Value x Price
parsed_value nonzero: 74021 / 75000 = 98.69%
pearson(log_value, log_price): 0.1503
spearman(parsed_value, price): 0.1544
ounce: n=44023, value median=16.00, price median=12.99, unit_price median=0.789, p95=7.235
count: n=18235, value median=10.00, price median=18.49, unit_price median=1.875, p95=49.950
fl oz: n=11327, value median=32.00, price median=11.99, unit_price median=0.320, p95=7.443
pound: n=240, value median=4.00, price median=25.21, unit_price median=6.798, p95=29.963

## Text Richness
spearman(text_len, price): 0.2580
spearman(word_count_raw, price): 0.2537
spearman(n_bullets, price): 0.0911
                  count    mean  median
text_len_bucket                        
(31.999, 186.8]   15000  19.629   9.990
(186.8, 467.0]    15021  20.561  10.970
(467.0, 850.0]    14989  21.828  12.300
(850.0, 1473.0]   14991  22.996  14.990
(1473.0, 7894.0]  14999  33.227  22.985

by n_bullets
           count    mean  median
n_bullets                       
0          20524  23.681  11.980
2           1893  19.096  10.535
3           4450  19.865  11.950
4           6681  21.775  13.610
5          35931  24.482  15.890
6           3272  22.170  12.990
7           1064  26.520  14.975
8            425  35.193  13.990
9            302  27.618  16.947
10           425  30.982  16.990
11            10  24.765  18.568
12             7  14.286  15.470

## Duplicate And Overlap Risk
train duplicate catalog affected rows: 193, duplicate groups: 93
duplicate catalog groups with different prices: 67
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                count  nunique     min     max    mean
catalog_content                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       
Item Name: PAPYRUS Everyday Card, 1 EA\nValue: 1.0\nUnit: Count\n                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   5        4  12.000  16.990  15.392
Item Name: Eden Foods Salt Gomasio Ssme Seawd\nValue: 1.0\nUnit: Count\n                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            3        3   9.860  10.990  10.515
Item Name: Rose’s Sweetened Grenadine Syrup 25oz Bottle | Perfect for Cocktails, Beverages, and Mixers\nBullet Point 1: Grenadine: A rich, pomegranate flavor, sweetened for perfect mixability in your favorite cocktails and spirits. It's also an ideal addition to non-alcoholic drinks, adding both a vibrant splash of color and delicious flavor.\nBullet Point 2: Trusted for Over a Century: Rose’s has been the go-to brand for premium mixers for more than 100 years, earning the trust of bartenders and cocktail enthusiasts alike.\nBullet Point 3: Exceptional Quality: Renowned for its consistent, high-quality mixers, Rose’s ensures your cocktails are always perfectly balanced and flavorful.\nBullet Point 4: Versatile Flavor Range: Available in a variety of flavors, including Lime, Grenadine, Peach, Blueberry, Sweet and Sour, Strawberry, and Simple Syrup, to complement a wide array of cocktail recipes.\nBullet Point 5: Perfect for Classic & Modern Cocktails: Whether you're mixing timeless drinks or creating new concoctions, Rose’s mixers add a touch of excellence to every beverage.\nValue: 25.0\nUnit: Fl Oz\n      3        3  17.980  36.980  26.647
Item Name: PAPYRUS Everyday Card, 1 EA\nProduct Description: Lifestyle\nValue: 1.0\nUnit: Count\n                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   3        3   9.970  17.990  14.983
Item Name: French's White Cheddar Crispy Fried Onions, 6 oz\nBullet Point 1: Made with real onions\nBullet Point 2: White cheddar and onion-flavored topping with a crispy, crunchy texture\nBullet Point 3: Resealable package for freshness\nBullet Point 4: Kosher certified; product of the USA\nBullet Point 5: Add a pop of cheesy, fried onion taste and texture to salads, soups and loaded mashed potatoes\nValue: 6.0\nUnit: Ounce\n                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      3        3   5.190  26.960  12.613
Item Name: AmazonFresh Hazelnut Flavored Coffee, Ground, Medium Roast, 12 Ounce\nBullet Point 1: Fragrant medium-light roast with toasted hazelnut flavor\nBullet Point 2: One 12-ounce bag of ground coffee\nBullet Point 3: 100% Arabica coffee grown in Central and South America\nBullet Point 4: Roasted and packed in the U.S.A.\nBullet Point 5: Shown as a serving suggestion\nBullet Point 6: An Amazon brand\nValue: 12.0\nUnit: Ounce\n                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  2        2   7.290   7.640   7.465
Item Name: Pukka Herbal Tea\nBullet Point 1: Pukka Herbal Tea\nBullet Point 2: Delicious Tea Flavor\nBullet Point 3: Enjoy Pukka Tea Anytime\nBullet Point 4: Easy to Make\nBullet Point 5: Trusted Company\nValue: 20.0\nUnit: Count\n                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             2        2   8.495  11.265   9.880
Item Name: Rose’s Sweetened Lime Syrup 1 Liter Bottle | Perfect for Cocktails, Beverages, and Mixers\nBullet Point 1: Sweetened Lime: Delivers a tangy, authentic lime flavor, made with real lime juice and perfectly sweetened for ideal mixability in your favorite cocktails, spirits, and non-alcoholic drinks\nBullet Point 2: Trusted for Over a Century: Rose’s has been the go-to brand for premium mixers for more than 100 years, earning the trust of bartenders and cocktail enthusiasts alike.\nBullet Point 3: Exceptional Quality: Renowned for its consistent, high-quality mixers, Rose’s ensures your cocktails are always perfectly balanced and flavorful.\nBullet Point 4: Versatile Flavor Range: Available in a variety of flavors, including Lime, Grenadine, Peach, Blueberry, Sweet and Sour, Strawberry, and Simple Syrup, to complement a wide array of cocktail recipes.\nBullet Point 5: Perfect for Classic & Modern Cocktails: Whether you're mixing timeless drinks or creating new concoctions, Rose’s mixers add a touch of excellence to every beverage.\nValue: 34.0\nUnit: Fl Oz\n                                           2        2  18.980  39.980  29.480
train duplicate image-link affected rows: 4887, groups: 2175
train-test exact catalog overlap groups: 190

## Simple Category Heuristics
               count   share    mean  median      p95
heur_cat                                             
grocery_food   58707  78.276  24.273   14.99   74.990
other          12644  16.859  20.939    9.99   77.476
home_kitchen    2028   2.704  22.385   11.99   75.790
beauty_health   1425   1.900  20.067   10.99   74.482
electronics      101   0.135  76.567   51.47  218.980
clothing          95   0.127  21.961   13.49   49.217

## Train/Test Drift On Parsed Fields
parsed_value: train mean=54.306, test mean=58.308, PSI=0.0001
text_len: train mean=908.887, test mean=910.763, PSI=0.0003
word_count_raw: train mean=147.852, test mean=148.146, PSI=0.0002
n_bullets: train mean=3.485, test mean=3.471, PSI=0.0003
unit distribution total variation distance: 0.0029
                train_pct  test_pct  diff_pp
unit_norm                                   
ounce              58.704    58.556   -0.148
fl oz              15.105    15.209    0.104
none                1.253     1.348    0.095
count              24.355    24.313   -0.041
pound               0.320     0.295   -0.025
pack                0.012     0.028    0.016
gram                0.052     0.040   -0.012
gramm               0.008     0.000   -0.008
can                 0.008     0.000   -0.008
fluid ounce(s)      0.008     0.003   -0.005
kg                  0.008     0.003   -0.005
each                0.028     0.023   -0.005