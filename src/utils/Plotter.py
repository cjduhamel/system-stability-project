import numpy as np
import matplotlib.pyplot as plt
import os

#Global variable to store the directory where the plots will be saved
PLOT_DIR = "./report/figures/" #default directory for saving plots

class Plotter:

    def __init__(self, plot_dir):
        self.plot_dir = plot_dir if (plot_dir[-1] == "/") else plot_dir + "/"
        self.set_plot_dir(self.plot_dir)
        

    #build a figure out of the given axes and labels
    @staticmethod
    def make_fig(fig, ax, title, xlabel, ylabel, xscale="linear", yscale="linear", v_lines : tuple[float, str] | None=None, h_lines : tuple[float, str] | None=None, legend=True, legend_position="best", filename=None, show=False):
        
        #set the title and labels
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)

        #create and label the vertical lines if they are provided (v_lines is a list of tuples)
        if v_lines is not None:
            for v_line in v_lines:
                ax.axvline(x=v_line[0], color='r', linestyle='--', label=v_line[1])

        #create and label the horizontal lines if they are provided (h_lines is a list of tuples)
        if h_lines is not None:
            for h_line in h_lines:
                ax.axhline(y=h_line[0], color='g', linestyle='--', label=h_line[1])

        #include a grid
        ax.grid()
        
        #set the scales
        ax.set_xscale(xscale)
        ax.set_yscale(yscale)

        # use tight layout to prevent overlap
        fig.tight_layout()

        #add a legend
        if legend:
            ax.legend(loc=legend_position)

        #save the figure
        if filename:
            #create the figures directory if it doesn't exist
            os.makedirs(PLOT_DIR, exist_ok=True)
            fig.savefig(f"{PLOT_DIR}{filename}")

        if show:
            plt.show()
            
    
    @staticmethod
    def create_axes(x_range=None, y_range=None, subplots=(1, 1)):
        fig, ax = plt.subplots(subplots[0], subplots[1])
        if x_range is not None:
            ax.set_xlim(x_range)
        if y_range is not None: 
            ax.set_ylim(y_range)
        return fig, ax

    @staticmethod
    def set_plot_dir(plot_dir):
        global PLOT_DIR
        PLOT_DIR = plot_dir if (plot_dir[-1] == "/") else plot_dir + "/"
