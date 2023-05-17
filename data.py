import numpy as np

class Data:
    def __init__(self, I: np.ndarray):
        """
        Initializes the data object to perform computations on I. 
        :param I: A NumPy array object. This should either be a 2D image, 
                  3D volume, or 4D array of volumes. If I is a 3D volume,
                  the indices should be organized as I[n, y, x], where n
                  is the slice index in the volume, and x and y are the
                  coordinates in the image. A 4D array should be organized
                  as I[t, n, y, x], where t is a volume for a given time-step.
        """
        self.I = I

      
    def create_constraints(self, t: float, m: float = 0.5) -> (np.ndarray, np.ndarray):
        """
        Creates boundary and normal constraints for a given input image I.
        :param t: for a 2D image, t is the embedded 3D coordinate value.
                  for a 3D and 4D volume, t is t_max, or the maximum 
                  separation distance between the first index and the
                  last index.
        :param m: the grayscale value to determine boundaries. Should leave at default = 0.5.
        :return: two NumPy arrays containing the boundary and normal constraints, respectively.
        """
        dim_I = len(self.I.shape)
        # I is a single 2D image.
        if dim_I == 2:
            return self._create_constraints2D(t, m)
        # I is a 3D volume.
        elif dim_I == 3:
            return self._create_constraints3D(t, m)
        # I is a 4D series of volumes under time lapses.
        elif dim_I == 4:
            return self._create_constraints4D(t, m)
        else:
            raise Exception("Invalid dimensions: " + str(dim_I))


    def _create_constraints2D(self, t: float, m: float = 0.5) -> (np.ndarray, np.ndarray):
        """ 
        Creates boundary and normal constraints for a given 2D image I.
        :param t: the third coordinate value to embed coordinates in 3D
        :param m: the grayscale value to determine boundaries. Should leave at default = 0.5.
        :return: two NumPy arrays containing the boundary and normal constraints, respectively.
        """
        h, w = self.I.shape
        boundary_constraints = []
        normal_constraints = []
        # Go through each pixel I(x, y) and 
        # generate constraints if conditions are met.
        for y in range(h):
            for x in range(w):
                c = self._constraints(self.I, 
                                      x, y, None, t, m)
                if c is not None:
                    b_pts, n_pts = c
                    for b in b_pts:  # Boundary constraints
                        boundary_constraints.append(b)
                    for n in n_pts:  # Normal constraints
                        normal_constraints.append(n)
        return np.array(boundary_constraints), np.array(normal_constraints)
    
    
    def _create_constraints3D(self, t_max: float, m: float = 0.5) -> (np.ndarray, np.ndarray):
        """ 
        Creates boundary and normal constraints for a given 3D volume I.
        :param t_max: the separation distance between the first image slice and the last image slice.
        :param m: the grayscale value to determine boundaries. Should leave at default = 0.5.
        :return: two NumPy arrays containing the boundary and normal constraints, respectively.
        """
        num_slices, h, w = self.I.shape
        boundary_constraints = []
        normal_constraints = []
        t_step = t_max / (num_slices - 1)
        curr_t = 0
        # Go through each slice i and pixel for I(i, x, y) and 
        # generate constraints if conditions are met.
        for i in range(num_slices):
            for y in range(h):
                for x in range(w):
                    c = self._constraints(self.I[i], 
                                          x, y, None, curr_t, m)
                    if c is not None:
                        b_pts, n_pts = c
                        for b in b_pts:  # Boundary constraints
                            boundary_constraints.append(b)
                        for n in n_pts:  # Normal constraints
                            normal_constraints.append(n)
            curr_t += t_step
        return np.array(boundary_constraints), np.array(normal_constraints)
    
    
    def _create_constraints4D(self, t_max: float, m: float = 0.5) -> (np.ndarray, np.ndarray):
        """ 
        Creates boundary and normal constraints for a given image I.
        :param t_max: the separation distance between the first image slice and the last image slice.
        :param m: the grayscale value to determine boundaries. Should leave at default = 0.5.
        :return: two NumPy arrays containing the boundary and normal constraints, respectively.
        """
        time_steps, num_slices, h, w = self.I.shape
        boundary_constraints = []
        normal_constraints = []
        t_step = t_max / (time_steps - 1)
        curr_t = 0
        # Go through each time step i and generate constraints for each volume
        # if conditions are met.
        for i in range(time_steps):
            for z in range(num_slices):
                for y in range(h):
                    for x in range(w):
                        #print('z:', z)
                        c = self._constraints(self.I[i, z], 
                                              x, y, z, curr_t, m)
                        if c is not None:
                            b_pts, n_pts = c
                            for b in b_pts:  # Boundary constraints
                                boundary_constraints.append(b)
                            for n in n_pts:  # Normal constraints
                                normal_constraints.append(n)
            curr_t += t_step
        return np.array(boundary_constraints), np.array(normal_constraints)
    
    
    def _constraints(self, I: np.ndarray, 
                     x: int, y: int, z: int, t: float, 
                     m: float = 0.5) -> np.ndarray:
        """ 
        Creates boundary and normal constraints for a given I(x, y), if available.
        Otherwise, return None.
        :param x: the index x for the image
        :param y: the index y for the image
        :param z: the slice index z for the volume, only used for 4D cases. Otherwise z
          is set to None
        :param t: the third coordinate value to embed coordinates in 3D
        :param m: the grayscale value to determine boundaries. Should leave at default = 0.5.
        :return: a NumPy array containing the boundary points and the normal points if it exists.
        """
        # Check east and south pixel neighbors
        bx, nx = self._east(I, x, y, z, t, m)
        by, ny = self._south(I, x, y, z, t, m)

        # Return in the format:
        # [[boundary constraints],
        #  [normal constraints ]]
        if bx is not None and by is not None:
            return np.array([[bx, by], 
                             [nx, ny]])
        elif bx is not None:
            return np.array([[bx], 
                             [nx]])
        elif by is not None:
            return np.array([[by], 
                             [ny]])
        else:
            return None
    
   
    def _east(self, I: np.ndarray, 
              x: int, y: int, z: int, t: float, 
              m: float = 0.5) -> (np.ndarray, np.ndarray):
        """ 
        Checks if the current pixel at I(x, y) is an edge by checking the east neighbor.
        If so, create a set containing a boundary point b and a normal point n, and 
        return both. Otherwise, return a set of None.
        :param x: the index x for the image
        :param y: the index y for the image
        :param z: the slice index z for the volume, only used for 4D cases. Otherwise z
                  is set to None
        :param t: the third coordinate value to embed coordinates in 3D
        :param m: the grayscale value to determine boundaries. Should leave at default = 0.5.
        :return: a tuple containing the boundary point and the normal point if it exists.
        """
        h, w = I.shape
        boundary, normal = None, None
        # Current pixel is black, pixel is not at edge of image, and neighbor is white 
        if I[y][x] < m and x < w - 1 and I[y][x + 1] > m:
            if z:
                boundary = np.array([x + 0.5, y, z, t])
                normal = boundary + np.array([0.9, 0, 0, 0])
            else:
                boundary = np.array([x + 0.5, y, t])
                normal = boundary + np.array([0.9, 0.0, 0])
        # Current pixel is white and (pixel is at edge of image or neighbor is black)
        elif I[y][x] > m and (x == w - 1 or I[y][x + 1] < m):
            if z:
                boundary = np.array([x + 0.5, y, z, t])
                normal = boundary - np.array([0.9, 0, 0, 0])
            else:
                boundary = np.array([x + 0.5, y, t])
                normal = boundary - np.array([0.9, 0, 0])
        return boundary, normal

    
    def _south(self, I: np.ndarray, 
               x: int, y: int, z: int, t: float, 
               m: float = 0.5) -> (np.ndarray, np.ndarray):
        """ 
        Checks if the current pixel at I(x, y) is an edge by checking the south neighbor.
        If so, create a set containing a boundary point b and a normal point n, and 
        return both. Otherwise, return a set of None.
        :param x: the index x for the image
        :param y: the index y for the image
        :param z: the slice index z for the volume, only used for 4D cases. Otherwise z
                  is set to None
        :param t: the third coordinate value to embed coordinates in 3D
        :param m: the grayscale value to determine boundaries. Should leave at default = 0.5.
        :return: a tuple containing the boundary point and the normal point if it exists.
        """
        h, w = I.shape
        boundary, normal = None, None
        # Current pixel is black, pixel is not at edge of image, and neighbor is white
        if I[y][x] < m and y < h - 1 and I[y + 1][x] > m:
            if z:
                boundary = np.array([x, y + 0.5, z, t])
                normal = boundary + np.array([0, 0.9, 0, 0])
            else:
                boundary = np.array([x, y + 0.5, t])
                normal = boundary + np.array([0, 0.9, 0])
        # Current pixel is white and (pixel is at edge of image or neighbor is black)
        elif I[y][x] > m and (y == h - 1 or I[y + 1][x] < m):
            if z:
                boundary = np.array([x, y + 0.5, z, t])
                normal = boundary - np.array([0, 0.9, 0, 0])
            else:
                boundary = np.array([x, y + 0.5, t])
                normal = boundary - np.array([0, 0.9, 0])
        # Otherwise, current pixel is not an edge.
        return boundary, normal