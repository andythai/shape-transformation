import pyvista as pv
import numpy as np

# Settings and paths
i0 = np.load('output/anim/M0.npy')
i1 = np.load('output/anim/M11.npy')
iinterp = np.load('output/anim/gravi-M0-M11-interp.npy')
out_path = 'output/anim/interp_LV-'

# Setup and iterate through volumes to make gif
vol_list = [i0, iinterp, i1]
title_list = ['0', '0.5', '1']
for i in range(len(vol_list)):
    title = title_list[i]
    curr_volume = vol_list[i]
    curr_volume = curr_volume.astype(np.uint8)
    curr_volume[curr_volume != 0] = 170
    
    
        
    pl = pv.Plotter(notebook=False, off_screen=True)
    pl.open_gif(out_path + str(i) + '.gif')
    
    if i != 0:
        prev_volume = vol_list[i-1]
        prev_volume = prev_volume.astype(np.uint8)
        prev_volume[prev_volume != 0] = 170
        prev_vol = pv.wrap(prev_volume)
        prev_vol.spacing = (10.0, 1.5625, 1.5625)
        #pl.add_mesh(prev_vol.extract_all_edges(), color='k')
        pl.add_volume(prev_vol, cmap='Greens', opacity="foreground", shade=False)
        
    vol = pv.wrap(curr_volume)
    vol.spacing = (10.0, 1.5625, 1.5625)
    pl.add_volume(vol, cmap="Reds", opacity="sigmoid_6", shade=True)
    pl.remove_scalar_bar()

    pl.add_text(title, position='upper_edge', color='white', 
                shadow=True, font_size=18)

    #pl.set_position([45.0, 167.96875, 1220.92255])
    pl.camera.zoom(4) # 2.5
    pl.set_background('black')
    pl.write_frame()
    pl.clear()
    
pl.close()