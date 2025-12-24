import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import squarify
class ChartCreator():
    def __init__(self,events,users):
        self.events=self._process_events(events)
        self.funnel_df=self._create_funnel_df(self.events)
        self.users=users.copy()
    def get_events(self):
        return self.events
    def get_users(self):
        return self.users
    def _process_events(self,events):
        events['timestamp'] = pd.to_datetime(events['timestamp'])
        return events.copy()
    def _create_funnel_df(self,events):
        funnel_steps = ['view', 'addtocart', 'transaction']
        # Group by visitor and event to find the first time they performed each action
        funnel_data = events.groupby(['visitorid', 'event'])['timestamp'].min().unstack()

        # Reorder columns to match the funnel flow
        # This creates a table where each row is a visitor and columns are the events
        funnel_data = funnel_data[funnel_steps]

        # Count how many unique visitors reached each stage
        counts = [
            funnel_data['view'].notnull().sum(),
            funnel_data['addtocart'].notnull().sum(),
            funnel_data['transaction'].notnull().sum()
        ]

        # Create a summary DataFrame
        funnel_df = pd.DataFrame({'Stage': funnel_steps, 'Users': counts})
        # 1. Overall Conversion (from the very start)
        funnel_df['Overall Conv %'] = (funnel_df['Users'] / counts[0] * 100).round(2)

        # 2. Step-to-Step Conversion (Retention from previous step)
        funnel_df['Step Conv %'] = funnel_df['Users'].pct_change().add(1).mul(100).fillna(100).round(2)
        return funnel_df
    def draw_funnel(self):
        funnel_steps = ['view', 'addtocart', 'transaction']
        funnel_df=self.funnel_df
        values=funnel_df["Users"].to_numpy()
        log_values = np.log10(values)
        pct_of_initial = [(v / values[0] * 100) for v in values]

        # Create custom text labels: "Value (Percentage%)"
        custom_labels = [
            f"{val:,}<br>{pct:.2f}% of Initial" 
            for val, pct in zip(values, pct_of_initial)
        ]
        # 2. Create the Figure
        fig = go.Figure(go.Funnel(
            y = funnel_steps,
            x = log_values,
            text=custom_labels,
            textinfo = "text",
            textposition = "inside",
            insidetextfont = dict(color="white", size=18),
            
            # Customizing colors and borders
            marker = {
                "color": ["#3b4992", "#5e4fa2", "#3288bd"], # Gradient of blues/purples
                "line": {"width": 2, "color": "rgba(255,255,255,0.2)"}
            },
            
            # The 'connector' is the bridge between stages
            connector = {
                "fillcolor": "rgba(100, 100, 100, 0.1)", 
                "line": {"color": "#636EFA", "width": 1}
            }
        ))

        # 3. Professional Layout Styling
        fig.update_layout(
        # REDUCE TITLE SIZE HERE
            title=dict(text="E-commerce Funnel (Log Scale)", font=dict(size=14)),
            template="plotly_dark",
            xaxis = dict(showticklabels=False, showgrid=False, zeroline=False),
            yaxis = dict(
                tickfont=dict(size=18, color="white"), # Increase size to 18
                title=None # Removes any redundant axis title
            ),
            margin=dict(l=20, r=20, t=40, b=20) # Tighten margins for dashboard
        )

        return fig

    def draw_cohort(self):
        events=self.events
        events['activity_month'] = events['timestamp'].dt.to_period('M')

        # 2. Identify the "Birth Month" (Cohort) for each visitor
        events['cohort_month'] = events.groupby('visitorid')['timestamp'].transform('min').dt.to_period('M')

        # 3. Calculate the "Cohort Index" (Months since first visit)
        # This turns dates into integers (0 = month of joining, 1 = one month later, etc.)
        events['cohort_index'] = (events['activity_month'].view(int) - events['cohort_month'].view(int))

        # 4. Count unique visitors in each cohort/index group
        cohort_data = events.groupby(['cohort_month', 'cohort_index'])['visitorid'].nunique().reset_index()

        # 5. Create the Pivot Table (Retention Matrix)
        cohort_matrix = cohort_data.pivot(index='cohort_month', columns='cohort_index', values='visitorid')

        # 6. Convert to Percentages (Retention Rate)
        cohort_size = cohort_matrix.iloc[:, 0]
        retention_matrix = cohort_matrix.divide(cohort_size, axis=0).fillna(0).round(3) * 100
        fig1, ax = plt.subplots(figsize=(4, 3))
        # REDUCE ANNOTATION SIZE (annot_kws)
        sns.heatmap(retention_matrix, annot=True, fmt=".1f", cmap="Blues", ax=ax, 
                    annot_kws={"size": 7}) 
        ax.set_title("Monthly Retention Cohorts (%)", fontsize=10)
        ax.tick_params(axis='both', which='major', labelsize=6) # Smaller axis labels
        #draw clv cohort
        df_sales = events[events['event'] == 'transaction'].copy()
        df_sales['price'] = pd.to_numeric(df_sales['price'])

        # 2. Create Period columns
        df_sales['activity_month'] = df_sales['timestamp'].dt.to_period('M')
        df_sales['cohort_month'] = df_sales.groupby('visitorid')['timestamp'].transform('min').dt.to_period('M')

        # 3. Calculate Cohort Index
        df_sales['cohort_index'] = (df_sales['activity_month'].view(int) - df_sales['cohort_month'].view(int))

        # 4. Sum revenue per cohort/index and pivot
        ltv_revenue = df_sales.groupby(['cohort_month', 'cohort_index'])['price'].sum().unstack()

        # 5. Calculate average LTV (Revenue / Initial Cohort Size)
        # Note: Use the total unique users from the original retention matrix for 'cohort_size'
        ltv_matrix = ltv_revenue.divide(cohort_size, axis=0)

        # 6. Make it cumulative (LTV grows over time)
        ltv_cumulative = ltv_matrix.cumsum(axis=1).round(2)

        fig2, ax = plt.subplots(figsize=(4, 3))
        # REDUCE ANNOTATION SIZE
        sns.heatmap(ltv_cumulative, annot=True, fmt='.1f', cmap='Reds', ax=ax,
                    annot_kws={"size": 7})
        ax.set_title('LTV Cohorts ', fontsize=10)
        ax.tick_params(axis='both', which='major', labelsize=6)
        return fig1, fig2
    def draw_segmentation_treemap(self, col_name="customer_category", color_map=None):
        if color_map is None:
            color_map = {
                'Champions': '#5DA5DA',
                'New Starters': '#FAA43A',
                'Occasional Shoppers': '#60BD68',
                'At-Risk Big Spenders': '#B276B2',
                'Gone Fishing': '#F15854'
            }

        # 1. Prepare Data
        summary = self.users.groupby(col_name).agg(
            Count=('CLV', 'size'),
            Avg_CLV=('CLV', 'mean')
        ).reset_index().sort_values('Count', ascending=False)
        
        total_users = summary['Count'].sum()
        summary['Percentage'] = (summary['Count'] / total_users * 100).round(1)
        
        # 2. SMART LABELLING: Prevent overflow by checking the percentage
        # If a box is less than 3% of the total, we hide the Avg CLV to save space
        def create_label(row):
            if row['Percentage'] > 3:
                return f"{row[col_name]}\n{int(row['Count']):,} users\n({row['Percentage']}%)\nAvg: ${row['Avg_CLV']:,.0f}"
            elif row['Percentage'] > 1:
                return f"{row[col_name]}\n({row['Percentage']}%)"
            else:
                return f"{row[col_name]}"

        summary['Label'] = summary.apply(create_label, axis=1)
        colors = [color_map.get(seg, '#999999') for seg in summary[col_name]]

        # 3. PLOTTING: Fix the "Large White Area"
        # We set a constrained layout and remove all padding
        fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
        
        squarify.plot(
            sizes=summary['Count'], 
            label=summary['Label'], 
            color=colors,
            alpha=0.8, 
            pad=True, # Adds a small 1px gap between boxes for professional look
            text_kwargs={'fontsize': 9, 'fontweight': 'bold', 'color': 'white', 'verticalalignment': 'center'}
        )

        # Remove the large white area
        plt.axis('off')
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        
        # Optional: Small, clean title inside the plot area or removed for dashboard
        plt.title("Customer Segment Distribution", fontsize=14, pad=10)
        
        return fig