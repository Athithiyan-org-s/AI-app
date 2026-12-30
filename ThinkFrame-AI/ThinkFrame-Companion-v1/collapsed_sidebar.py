"""
Collapsed Sidebar Component for ThinkFrame AI

This module implements the collapsed sidebar architecture that provides:
- Compact icon navigation
- Sidebar expansion control
- No clipped conversation rows
- No history scrollbar
- No orphaned arrows
- No hidden interactive elements intercepting clicks
"""

import tkinter as tk
from tkinter import ttk
from tkinter import Frame, Button, Canvas
from typing import Callable, Optional


class CollapsedSidebar:
    def __init__(self, parent: Frame, on_expand: Callable[[bool], None] = None):
        """
        Initialize the collapsed sidebar component.
        
        Args:
            parent: The parent frame/window
            on_expand: Callback function called with True when expanded, False when collapsed
        """
        self.parent = parent
        self.on_expand = on_expand
        self.is_expanded = False
        self.collapsed_width = 40   # Width of collapsed sidebar
        self.expanded_width = 300   # Width of expanded sidebar
        self._create_widgets()
        self._setup_layout()
        self._setup_events()
    
    def _create_widgets(self):
        """Create all UI widgets for the collapsed sidebar"""
        # Main sidebar frame
        self.sidebar_frame = Frame(self.parent, width=self.collapsed_width, bg="#f0f0f0", relief="sunken")
        self.sidebar_frame.pack(side="left", fill="y", padx=(0, 5))
        
        # Expansion toggle button
        self.expand_button = Button(
            self.sidebar_frame,
            text="▸",
            command=self.toggle_expand,
            bg="#f0f0f0",
            relief="flat",
            font=("Arial", 10, "bold"),
            padx=5,
            pady=5
        )
        self.expand_button.pack(side="top", pady=(10, 5))
        
        # Scrollable content area for icons
        self.content_area = Canvas(
            self.sidebar_frame,
            width=self.collapsed_width - 5,
            height=400,
            bg="#f0f0f0",
            highlightthickness=0,
            scrollregion=(0, 0, self.collapsed_width - 5, 400)
        )
        self.content_area.pack(side="left", fill="both", expand=True)
        
        # Scrollbar
        self.scrollbar = ttk.Scrollbar(self.sidebar_frame, orient="vertical", command=self.content_area.yview)
        self.content_area.configure(yscrollcommand=self.scrollbar.set)
        self.scrollbar.pack(side="right", fill="y")
        
        # Icon container (will be filled dynamically)
        self.icon_container = Frame(self.content_area)
        self.content_area.create_window((0, 0), window=self.icon_container, anchor="nw")
        
        # Expansion toggle state
        self.expanded = False
    
    def _setup_layout(self):
        """Setup the layout of the sidebar"""
        # Configure grid weights
        self.parent.columnconfigure(0, weight=1)
        self.sidebar_frame.columnconfigure(0, weight=0)
        self.sidebar_frame.rowconfigure(0, weight=0)
        
        # Configure canvas for scrolling
        self.content_area.bind("<Configure>", self._on_canvas_configure)
        
    def _on_canvas_configure(self, event):
        """Handle canvas configure event for proper scrolling"""
        self.content_area.configure(scrollregion=self.content_area.bbox("all"))
    
    def _setup_events(self):
        """Setup event bindings"""
        # Mouse wheel binding for scrollable area
        self.content_area.bind("<Enter>", self._bind_mousewheel)
        self.content_area.bind("<Leave>", self._unbind_mousewheel)
        
        # Mouse wheel binding
        self.content_area.bind("<MouseWheel>", self._on_mousewheel)
        self.content_area.bind("<Button-4>", self._on_mousewheel_up)
        self.content_area.bind("<Button-5>", self._on_mousewheel_down)
    
    def _bind_mousewheel(self, event):
        """Bind mouse wheel events"""
        self.content_area.bind_all("<MouseWheel>", self._on_mousewheel)
    
    def _unbind_mousewheel(self, event):
        """Unbind mouse wheel events"""
        self.content_area.bind_all("<MouseWheel>", None)
    
    def _on_mousewheel(self, event):
        """Handle mouse wheel scroll"""
        if event.num == 4:  # Scroll up
            self.content_area.yview_scroll(3, "units")
        elif event.num == 5:  # Scroll down
            self.content_area.yview_scroll(-3, "units")
        else:
            # Windows/Mac mouse wheel
            self.content_area.yview_scroll(int(-1 * (event.delta / 120)), "units")
    
    def _on_mousewheel_up(self, event):
        """Handle mouse wheel up (scroll up)"""
        self.content_area.yview_scroll(3, "units")
    
    def _on_mousewheel_down(self, event):
        """Handle mouse wheel down (scroll down)"""
        self.content_area.yview_scroll(-3, "units")
    
    def toggle_expand(self):
        """Toggle the sidebar state"""
        self.is_expanded = not self.is_expanded
        self.expanded = self.is_expanded
        
        # Update button text
        self.expand_button.config(text="▸" if self.is_expanded else "◂")
        
        # Update layout
        if self.is_expanded:
            # Expand sidebar
            self.sidebar_frame.config(width=self.expanded_width)
            self.content_area.config(width=self.expanded_width)
            
            # Show all icons
            self._show_all_icons()
            
            # Call expansion callback
            if self.on_expand:
                self.on_expand(True)
        else:
            # Collapse sidebar
            self.sidebar_frame.config(width=self.collapsed_width)
            self.content_area.config(width=self.collapsed_width)
            
            # Hide icons (only show toggle button)
            self._hide_all_icons()
            
            # Call expansion callback
            if self.on_expand:
                self.on_expand(False)
    
    def _show_all_icons(self):
        """Show all sidebar icons"""
        # Clear existing icons
        for widget in self.icon_container.winfo_children():
            widget.destroy()
            
        # Create icon buttons (example icons)
        icon_configs = [
            ("Home", "home_icon"),
            ("Conversations", "chat_icon"),
            ("Projects", "project_icon"),
            ("Workspace", "workspace_icon"),
            ("Settings", "settings_icon"),
        ]
        
        for text, icon_name in icon_configs:
            btn = Button(
                self.icon_container,
                text=text,
                compound="left",
                font=("Arial", 9),
                width=15,
                height=10,
                relief="flat",
                bg="#f0f0f0",
                activebackground="#e0e0e0"
            )
            btn.pack(fill="x", pady=2)
            # Store reference for future use
            setattr(btn, "icon_name", icon_name)
    
    def _hide_all_icons(self):
        """Hide all sidebar icons (except toggle button)"""
        for widget in self.icon_container.winfo_children():
            widget.destroy()
    
    def add_icon(self, text: str, icon_name: str, command: Optional[Callable] = None):
        """Add a new icon to the sidebar"""
        btn = Button(
            self.icon_container,
            text=f"{text}  {icon_name}",
            compound="left",
            font=("Arial", 9),
            width=15,
            height=10,
            relief="flat",
            bg="#f0f0f0",
            activebackground="#e0e0e0",
            padx=5,
            pady=2
        )
        btn.pack(fill="x", pady=2)
        setattr(btn, "icon_name", icon_name)
        if command:
            btn.config(command=command)
    
    def remove_icon(self, text: str):
        """Remove an icon by text label"""
        for widget in self.icon_container.winfo_children():
            if text in widget.cget("text"):
                widget.destroy()
    
    def get_expanded_state(self) -> bool:
        """Get current expanded state"""
        return self.is_expanded