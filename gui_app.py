import os
import time
import threading
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from recommender import ContentBasedRecommender, ItemBasedCFRecommender, SVDRecommender

class CinematchApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Cinematch AI | Desktop Recommender")
        self.root.geometry("1100x750")
        self.root.minsize(950, 600)
        
        # Colors - Zinc Dark Theme
        self.bg_color = "#09090b"
        self.card_color = "#0c0c0f"
        self.border_color = "#1e1e24"
        self.text_color = "#fafafa"
        self.text_muted = "#71717a"
        self.accent_color = "#2563eb"
        
        # Configure Root Styles
        self.root.configure(bg=self.bg_color)
        self.setup_styles()
        
        # Data & Models Variables
        self.movies_df = None
        self.ratings_df = None
        self.train_df = None
        self.test_df = None
        
        self.cb_model = None
        self.ib_model = None
        self.svd_model = None
        
        self.models_loaded = False
        
        # GUI Variable bindings
        self.user_id_var = tk.StringVar(value="1")
        self.algo_var = tk.StringVar(value="SVD")
        self.min_rating_var = tk.DoubleVar(value=3.0)
        self.genre_vars = {}
        
        self.genres_list = [
            "Action", "Adventure", "Animation", "Children's", "Comedy", 
            "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", 
            "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", 
            "Thriller", "War", "Western"
        ]
        
        # Create Layout
        self.create_widgets()
        
        # Start background model loading
        self.start_background_loading()

    def setup_styles(self):
        style = ttk.Style()
        style.theme_use("clam")
        
        # Main frames
        style.configure("TFrame", background=self.bg_color)
        style.configure("Card.TFrame", background=self.card_color, borderwidth=1, relief="solid")
        
        # Labels
        style.configure("TLabel", background=self.bg_color, foreground=self.text_color, font=("Arial", 10))
        style.configure("Title.TLabel", background=self.bg_color, foreground=self.text_color, font=("Arial", 16, "bold"))
        style.configure("CardTitle.TLabel", background=self.card_color, foreground=self.text_color, font=("Arial", 11, "bold"))
        style.configure("Subtitle.TLabel", background=self.bg_color, foreground=self.text_muted, font=("Arial", 9))
        style.configure("Status.TLabel", background=self.card_color, foreground=self.accent_color, font=("Arial", 9, "italic"))
        
        # Buttons
        style.configure("TButton", background=self.accent_color, foreground=self.text_color, borderwidth=0, font=("Arial", 10, "bold"), padding=8)
        style.map("TButton", background=[("active", "#1d4ed8")])
        
        style.configure("Theme.TButton", background=self.card_color, foreground=self.text_color, borderwidth=1, font=("Arial", 9))
        
        # Radio / Check buttons
        style.configure("TRadiobutton", background=self.card_color, foreground=self.text_color, font=("Arial", 9))
        style.map("TRadiobutton", background=[("active", self.card_color)], foreground=[("active", self.accent_color)])
        
        style.configure("TCheckbutton", background=self.card_color, foreground=self.text_color, font=("Arial", 9))
        style.map("TCheckbutton", background=[("active", self.card_color)], foreground=[("active", self.accent_color)])
        
        # Entries
        style.configure("TEntry", fieldbackground=self.bg_color, foreground=self.text_color, borderwidth=1)
        
        # Treeview (Table) Customization
        style.configure("Treeview", 
                        background=self.card_color, 
                        foreground=self.text_color, 
                        fieldbackground=self.card_color,
                        rowheight=26, 
                        font=("Arial", 9),
                        borderwidth=0)
        style.configure("Treeview.Heading", 
                        background=self.bg_color, 
                        foreground=self.text_muted, 
                        font=("Arial", 9, "bold"), 
                        borderwidth=1, 
                        relief="flat")
        style.map("Treeview", background=[("selected", self.accent_color)])
        style.map("Treeview.Heading", background=[("active", self.bg_color)])

    def create_widgets(self):
        # Master padding frame
        main_container = ttk.Frame(self.root, padding=20)
        main_container.pack(fill="both", expand=True)
        
        # 1. Header Row
        header_frame = ttk.Frame(main_container)
        header_frame.pack(fill="x", pady=(0, 15))
        
        title_label = ttk.Label(header_frame, text="🎬 Cinematch AI Recommender", style="Title.TLabel")
        title_label.pack(side="left")
        
        self.status_label = ttk.Label(header_frame, text="Loading MovieLens 1M dataset...", style="Status.TLabel")
        self.status_label.pack(side="right", padx=10)
        
        subtitle_label = ttk.Label(main_container, text="Desktop App supporting genre preference filters and SVD / Collaborative matrix calculations.", style="Subtitle.TLabel")
        subtitle_label.pack(fill="x", pady=(0, 15))
        
        # 2. Main Panels Layout (Left Panel: Controls, Right Panel: Output)
        panels_frame = ttk.Frame(main_container)
        panels_frame.pack(fill="both", expand=True)
        
        # Left Panel (Controls) - width weight 3
        left_panel = ttk.Frame(panels_frame, width=320, padding=(0, 0, 10, 0))
        left_panel.pack(side="left", fill="both", expand=False)
        
        # Control Card
        ctrl_card = ttk.Frame(left_panel, style="Card.TFrame", padding=15)
        ctrl_card.pack(fill="both", expand=True)
        
        # Label: User Profile Settings
        user_header = ttk.Label(ctrl_card, text="1. User Target Configuration", style="CardTitle.TLabel")
        user_header.pack(anchor="w", pady=(0, 10))
        
        # User ID Input
        user_id_label = ttk.Label(ctrl_card, text="Target User ID (1 - 6040):")
        user_id_label.pack(anchor="w")
        self.user_entry = ttk.Entry(ctrl_card, textvariable=self.user_id_var)
        self.user_entry.pack(fill="x", pady=(2, 10))
        self.user_entry.config(state="disabled") # Disable until loaded
        
        # Button: Load history
        self.load_hist_btn = ttk.Button(ctrl_card, text="View User History", command=self.load_user_history)
        self.load_hist_btn.pack(fill="x", pady=(0, 15))
        self.load_hist_btn.config(state="disabled")
        
        # Divider Line
        ttk.Separator(ctrl_card, orient="horizontal").pack(fill="x", pady=(0, 15))
        
        # Label: Filter Genres
        genre_header = ttk.Label(ctrl_card, text="2. Preferred Genres / Categories", style="CardTitle.TLabel")
        genre_header.pack(anchor="w", pady=(0, 5))
        
        # Checkboxes for Genres (placed in a 3-column Grid inside a Frame)
        genres_grid = ttk.Frame(ctrl_card, style="Card.TFrame")
        genres_grid.pack(fill="x", pady=(0, 15))
        
        for idx, g_name in enumerate(self.genres_list):
            self.genre_vars[g_name] = tk.BooleanVar(value=False)
            cb = ttk.Checkbutton(genres_grid, text=g_name, variable=self.genre_vars[g_name])
            row = idx // 2
            col = idx % 2
            cb.grid(row=row, column=col, sticky="w", padx=5, pady=2)
            
        # Divider
        ttk.Separator(ctrl_card, orient="horizontal").pack(fill="x", pady=(0, 15))
        
        # Label: Recommendation Logic
        logic_header = ttk.Label(ctrl_card, text="3. Recommendation Strategy", style="CardTitle.TLabel")
        logic_header.pack(anchor="w", pady=(0, 10))
        
        # Radio Buttons
        self.svd_radio = ttk.Radiobutton(ctrl_card, text="SciPy Truncated SVD (Matrix Factorization)", variable=self.algo_var, value="SVD")
        self.svd_radio.pack(anchor="w", pady=2)
        self.svd_radio.config(state="disabled")
        
        self.ib_radio = ttk.Radiobutton(ctrl_card, text="Item-Based CF (Adjusted Cosine)", variable=self.algo_var, value="ItemBased")
        self.ib_radio.pack(anchor="w", pady=2)
        self.ib_radio.config(state="disabled")
        
        self.cb_radio = ttk.Radiobutton(ctrl_card, text="Content-Based (TF-IDF on Genres)", variable=self.algo_var, value="Content")
        self.cb_radio.pack(anchor="w", pady=2)
        self.cb_radio.config(state="disabled")
        
        # Action Button: Suggest
        self.suggest_btn = ttk.Button(ctrl_card, text="🎬 Suggest Movies", command=self.generate_suggestions)
        self.suggest_btn.pack(fill="x", pady=(20, 0))
        self.suggest_btn.config(state="disabled")
        
        # Right Panel (Output grid)
        right_panel = ttk.Frame(panels_frame, padding=(10, 0, 0, 0))
        right_panel.pack(side="right", fill="both", expand=True)
        
        # Output tabs
        self.out_tabs = ttk.Notebook(right_panel)
        self.out_tabs.pack(fill="both", expand=True)
        
        # Tab 1: Recommendations Table
        recs_tab = ttk.Frame(self.out_tabs)
        self.out_tabs.add(recs_tab, text="🍿 Suggested Movies")
        
        # Treeview widget inside Recs Tab
        tree_scroll = ttk.Scrollbar(recs_tab)
        tree_scroll.pack(side="right", fill="y")
        
        self.tree = ttk.Treeview(recs_tab, columns=("rank", "title", "genres", "score"), show="headings", yscrollcommand=tree_scroll.set)
        self.tree.pack(fill="both", expand=True)
        
        tree_scroll.config(command=self.tree.yview)
        
        self.tree.heading("rank", text="Rank")
        self.tree.heading("title", text="Movie Title")
        self.tree.heading("genres", text="Genres")
        self.tree.heading("score", text="Predicted Score")
        
        self.tree.column("rank", width=50, anchor="center")
        self.tree.column("title", width=380, anchor="w")
        self.tree.column("genres", width=250, anchor="w")
        self.tree.column("score", width=120, anchor="center")
        
        # Tab 2: User History Table
        history_tab = ttk.Frame(self.out_tabs)
        self.out_tabs.add(history_tab, text="📜 User Ratings History")
        
        hist_scroll = ttk.Scrollbar(history_tab)
        hist_scroll.pack(side="right", fill="y")
        
        self.hist_tree = ttk.Treeview(history_tab, columns=("title", "genres", "rating", "date"), show="headings", yscrollcommand=hist_scroll.set)
        self.hist_tree.pack(fill="both", expand=True)
        
        hist_scroll.config(command=self.hist_tree.yview)
        
        self.hist_tree.heading("title", text="Movie Title")
        self.hist_tree.heading("genres", text="Genres")
        self.hist_tree.heading("rating", text="Rating Given")
        self.hist_tree.heading("date", text="Date Rated")
        
        self.hist_tree.column("title", width=380, anchor="w")
        self.hist_tree.column("genres", width=250, anchor="w")
        self.hist_tree.column("rating", width=100, anchor="center")
        self.hist_tree.column("date", width=120, anchor="center")

    def start_background_loading(self):
        # Create thread to train models asynchronously so GUI does not hang
        threading.Thread(target=self.load_data_and_models, daemon=True).start()

    def load_data_and_models(self):
        try:
            movies_path = os.path.join("data", "ml-1m", "movies.dat")
            ratings_path = os.path.join("data", "ml-1m", "ratings.dat")
            
            if not os.path.exists(movies_path) or not os.path.exists(ratings_path):
                self.update_status("Error: MovieLens 1M files missing!")
                messagebox.showerror("Error", "Dataset not found. Please run download_data.py first.")
                return
                
            self.update_status("Reading datasets...")
            self.movies_df = pd.read_csv(movies_path, sep='::', header=None, names=['movieId', 'title', 'genres'], engine='python', encoding='latin-1')
            self.ratings_df = pd.read_csv(ratings_path, sep='::', header=None, names=['userId', 'movieId', 'rating', 'timestamp'], engine='python')
            
            # Train Split
            self.train_df, self.test_df = train_test_split(self.ratings_df, test_size=0.2, random_state=42)
            
            self.update_status("Training Content-Based Model...")
            self.cb_model = ContentBasedRecommender()
            self.cb_model.fit(self.movies_df, self.train_df)
            
            self.update_status("Training Item-Based CF Model...")
            self.ib_model = ItemBasedCFRecommender(k_neighbors=20)
            self.ib_model.fit(self.movies_df, self.train_df)
            
            self.update_status("Training Truncated SVD Model...")
            self.svd_model = SVDRecommender(n_factors=20)
            self.svd_model.fit(self.movies_df, self.train_df)
            
            self.models_loaded = True
            self.update_status("Cinematch AI Ready")
            self.enable_controls()
            
        except Exception as e:
            self.update_status(f"Error loading models: {str(e)[:30]}...")
            messagebox.showerror("Error", f"Failed to train models: {str(e)}")

    def update_status(self, text):
        self.root.after(0, lambda: self.status_label.config(text=text))

    def enable_controls(self):
        def task():
            self.user_entry.config(state="normal")
            self.load_hist_btn.config(state="normal")
            self.svd_radio.config(state="normal")
            self.ib_radio.config(state="normal")
            self.cb_radio.config(state="normal")
            self.suggest_btn.config(state="normal")
        self.root.after(0, task)

    def load_user_history(self):
        if not self.models_loaded:
            return
            
        try:
            user_id = int(self.user_id_var.get())
        except ValueError:
            messagebox.showwarning("Warning", "Please enter a valid numeric User ID.")
            return
            
        if user_id not in self.ratings_df['userId'].values:
            messagebox.showinfo("Not Found", f"User ID {user_id} does not exist in dataset ratings.")
            return
            
        # Get history
        user_history = self.train_df[self.train_df['userId'] == user_id]
        user_history_details = pd.merge(user_history, self.movies_df, on='movieId').sort_values(by='rating', ascending=False)
        
        # Clear Treeview
        self.hist_tree.delete(*self.hist_tree.get_children())
        
        # Populate history
        for _, row in user_history_details.iterrows():
            dt_str = time.strftime('%b %d, %Y', time.localtime(row['timestamp']))
            rating_str = f"{row['rating']} ⭐"
            self.hist_tree.insert("", "end", values=(row['title'], row['genres'], rating_str, dt_str))
            
        self.out_tabs.select(1) # Switch to User history tab
        self.update_status(f"Loaded history for User {user_id}")

    def generate_suggestions(self):
        if not self.models_loaded:
            return
            
        try:
            user_id = int(self.user_id_var.get())
        except ValueError:
            messagebox.showwarning("Warning", "Please enter a valid numeric User ID.")
            return
            
        algo = self.algo_var.get()
        
        # 1. Fetch recommendations from selected model
        self.update_status(f"Generating suggestions using {algo}...")
        
        if algo == "SVD":
            recs = self.svd_model.recommend(user_id, top_n=100)
            score_col = 'predicted_rating'
            score_format = "{:.2f} ⭐"
        elif algo == "ItemBased":
            recs = self.ib_model.recommend(user_id, top_n=100)
            score_col = 'predicted_rating'
            score_format = "{:.2f} ⭐"
        else: # Content
            recs = self.cb_model.recommend(user_id, top_n=100)
            score_col = 'similarity'
            score_format = "{:.4f}"
            
        # 2. Filter based on preferred genres (Categories)
        selected_genres = [g for g, var in self.genre_vars.items() if var.get()]
        
        if len(selected_genres) > 0:
            def matches_genres(genres_str):
                movie_genres = genres_str.split('|')
                return any(g in movie_genres for g in selected_genres)
            recs = recs[recs['genres'].apply(matches_genres)]
            
        # Get top 15 remaining
        top_recs = recs.head(15)
        
        # 3. Populate suggestions Treeview
        self.tree.delete(*self.tree.get_children())
        
        if len(top_recs) == 0:
            self.tree.insert("", "end", values=("", "No matching movies found", "Try selecting fewer genre filters", ""))
        else:
            for idx, row in top_recs.reset_index(drop=True).iterrows():
                score_str = score_format.format(row[score_col])
                self.tree.insert("", "end", values=(idx+1, row['title'], row['genres'], score_str))
                
        self.out_tabs.select(0) # Switch to recommendations tab
        self.update_status("Suggestions generated successfully")

if __name__ == "__main__":
    root = tk.Tk()
    app = CinematchApp(root)
    root.mainloop()
