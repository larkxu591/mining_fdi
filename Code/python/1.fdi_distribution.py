"""
This file is used to describe Figure 1a, 1b
(a) Global distribution of nine critical metal mineral mines.
(b) Share of mines with FDI by each country.

Note:fdi_distribution.csv file is made manually, it combined nine type mineral data from \Data\temp\1.Mine_data.
"""


# ---------- Import libraries ----------
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import FuncFormatter

# %%
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['axes.edgecolor'] = 'black'
plt.rcParams['axes.linewidth'] = 1
plt.rcParams['axes.labelsize'] = 13
plt.rcParams['xtick.labelsize'] = 13
plt.rcParams['ytick.labelsize'] = 13

# ---------- Load map and data ----------
world = gpd.read_file(r"..\..\Data\use\1.Description\1.Global_distribution\ne_110m_admin_0_countries\ne_110m_admin_0_countries.shp")
df = pd.read_csv(r"..\..\Data\use\1.Description\1.Global_distribution\1.fdi_distribution.csv")
print(world.columns)
print(world["NAME"].unique())
print(df.dtypes)
df.info()
print(df.head())
print(df.shape)

#see Taiwan
print(world[world["NAME"].str.contains("Taiwan", na=False)])

# make Taiwan as one part of China
world.loc[world["NAME"] == "Taiwan", "NAME"] = "China"

# unify country name in ne_110m_admin_0_countries and our data
name_mapping = {
    "USA": "United States of America",             # USA -> United States of America
    "Rep. Of the Congo": "Congo",                  # 刚果（布） -> Congo
    "Dem. Pep. Congo": "Dem. Rep. Congo",         # 刚果（金） -> Dem. Rep. Congo
    "Dominican Republic": "Dominican Rep.",       # 多米尼加 -> Dominican Rep.
    "Equatorial Guinea": "Eq. Guinea",            # 赤道几内亚 -> Eq. Guinea
    "Türkiye": "Turkey",                           # Türkiye -> Turkey
    "Pacific Ocean": None,                         # 太平洋，不属于国家，映射为 None 或删除
    "Kalaallit Nunaat (Greenland)": "Greenland",    # Greenland -> Greenland
    "Nauru": "Nauru",                              # Nauru -> Nauru
    "Bosnia & Herzegovina": "Bosnia and Herz.",   # Bosnia and Herzegovina -> Bosnia and Herz.
    "Tonga": "Tonga",                              # Tonga -> Tonga
    "Eswatini": "eSwatini"                          # case matching
}


df['country_corrected'] = df['country'].replace(name_mapping)

# 再 merge
world_fdi = world.merge(
    df.groupby("country_corrected")["mine_is_fdi"].mean().reset_index(),
    how="left",
    left_on="NAME",
    right_on="country_corrected"
)

# supplement: check if when mine_is_fdi=1, Owner Country/Region and country are different
fdi = df[df["mine_is_fdi"] == 1]
if (fdi["Owner Country/Region"] != fdi["country"]).all():
    print("Success: All FDI cases have different Owner and Host countries.")
else:
    print("Problem detected.")


# supplement: check which countries have home_country_is_msp=1, and list their Owner Country/Region
msp_countries = df.loc[
    df["home_country_is_msp"] == 1,
    "Owner Country/Region"
].dropna().unique()
print(msp_countries)

#check Mine types
print(df.dtypes)
print(df["Mine"].unique())
df.info()

# ---------- Data cleaning ----------
df = df.dropna(subset=["latitude", "longitude"])
df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")

# ---------- Create GeoDataFrame ----------
gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["longitude"], df["latitude"]), crs="EPSG:4326")

# ---------- Calculate FDI share by country ----------
country_fdi = df.groupby("country_corrected")["mine_is_fdi"].mean().reset_index()
country_fdi["fdi_percent"] = country_fdi["mine_is_fdi"] * 100
world_fdi = world.merge(country_fdi, how="left", left_on="NAME", right_on="country_corrected")




# ---------- Axis format ----------
def degree_formatter(x, pos):
    return f"{abs(x):.0f}°{'W' if x < 0 else 'E'}"

def lat_formatter(y, pos):
    return f"{abs(y):.0f}°{'S' if y < 0 else 'N'}"



# ---------- Figure 1a: Global mine distribution ----------
# %%
fig1, ax1 = plt.subplots(figsize=(12, 6), dpi=300)
world.plot(ax=ax1, color="lightgrey", edgecolor="black", linewidth=0.3)

sns.scatterplot(
    data=gdf,
    x="longitude", y="latitude",
    hue="Mine", palette="tab10",
    s=4, linewidth=0,
    ax=ax1
)

ax1.set_xlabel("Longitude")
ax1.set_ylabel("Latitude")
ax1.xaxis.set_major_formatter(FuncFormatter(degree_formatter))
ax1.yaxis.set_major_formatter(FuncFormatter(lat_formatter))
ax1.legend(title="Mine Type", loc="lower left", frameon=True, fontsize=13, title_fontsize=13)
ax1.set_xlim(-180, 180)
ax1.set_ylim(-60, 85)
ax1.spines['top'].set_visible(True)
ax1.spines['right'].set_visible(True)

plt.tight_layout()
plt.show()

plt.savefig(r"..\..\Results\Figures\1.mine_distribution.jpg", dpi=500, bbox_inches='tight')



# ---------- Figure 1b: FDI share map ----------
fig2, ax2 = plt.subplots(figsize=(12, 6), dpi=300)

# plot all country borders (ensure countries with FDI=0 are also displayed)
world.plot(ax=ax2, color="lightgrey", edgecolor="black", linewidth=0.3)

# overlay FDI share data
world_fdi.plot(
    ax=ax2,
    column="fdi_percent",
    cmap="Blues",
    linewidth=0.5,
    edgecolor="black",
    missing_kwds={"color": "lightgrey", "edgecolor": "black"}
)

# set axis and labels
ax2.set_xlabel("Longitude")
ax2.set_ylabel("Latitude")
ax2.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{abs(x):.0f}°{'W' if x < 0 else 'E'}"))
ax2.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{abs(y):.0f}°{'S' if y < 0 else 'N'}"))
ax2.set_xlim(-180, 180)
ax2.set_ylim(-60, 85)
ax2.spines['top'].set_visible(True)
ax2.spines['right'].set_visible(True)

# ---------- Embedded vertical colorbar ----------
# set colorbar style
sm = plt.cm.ScalarMappable(cmap="Blues", norm=plt.Normalize(vmin=0, vmax=100))

# create a vertical colorbar inside the figure
# parameters: [left margin, bottom margin, width, height], in figure coordinates (0~1)
cbar_ax = fig2.add_axes([0.13, 0.22, 0.015, 0.25])  # 可微调位置
cbar = plt.colorbar(sm, cax=cbar_ax, orientation='vertical')

# set colorbar format
cbar.set_label("FDI Share (%)", fontsize=13, labelpad=4)
cbar.ax.tick_params(labelsize=13, width=0.5)
cbar.outline.set_edgecolor('black')
cbar.outline.set_linewidth(0.6)



plt.tight_layout()
plt.show()

plt.savefig(r"..\..\Results\Figures\2.fdi_share_map.jpg", dpi=500, bbox_inches='tight')
