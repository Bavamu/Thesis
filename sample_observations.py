import dask.dataframe as dd
import pandas as pd
import xarray as xr
import os
import numpy as np

class observationSampler():
    def __init__(self, ds):
        self.ds = ds

    def get_nmin(self, ds:xr.Dataset) -> int:
        """
        To guarantee that we get the same nr of observations for each time step, 
        we calculate the nr of outside, core and peri observations for each time step.
        Subsequently, we look at the minimum nr of observations for each category over all time steps and
        take the minimum as our target nr of observations.
        """

        n_core_min = (ds['inside_eddy'] == 2).sum(dim='trajectory').min().values
        # print(ds['inside_eddy'].values)
        # print((ds['inside_eddy'] == 2).sum(dim='trajectory').values)
        n_peri_min = (ds['inside_eddy'] == 1).sum(dim='trajectory').min().values
        n_out_min = (ds['inside_eddy'] == 0).sum(dim='trajectory').min().values
        return np.min([n_core_min, n_peri_min, n_out_min])
    
    def get_dataframe_repartitioned_by_obs(self, ds:xr.Dataset) -> dd.DataFrame:
        df = ds.to_dask_dataframe()
        df = df.set_index('obs')
        df = df.repartition(divisions=list(range(self.Nobs+1)), force=True)  # one partition per obs
        return df

    def sample_loop(self, df:pd.DataFrame):
        df_out = df[df['inside_eddy'] == 0]
        df_peri = df[df['inside_eddy'] == 1]
        df_core = df[df['inside_eddy'] == 2]

        # print(df_core['lon'].mean())
        # print(type(df_core['lon'].mean()))
        lon_center = df_core['lon'].mean()
        lat_center = df_core['lat'].mean()

        # Calculate squared distances from the eddy center 
        df_out = df_out.assign(squared_distance=(df_out['lon'] - lon_center) ** 2 + (df_out['lat'] - lat_center) ** 2)
        df_out_sampled = df_out.nsmallest(self.n_min, 'squared_distance').drop(columns=['squared_distance'])

        df_peri_sampled = df_peri.sample(n=self.n_min, replace=False, random_state=42)
        df_core_sampled = df_core.sample(n=self.n_min, replace=False, random_state=42)

        df_sampled = pd.concat([df_core_sampled, df_peri_sampled, df_out_sampled])

        return df_sampled
    
    # def sample_per_group(self, df:dd.DataFrame, frac:float):
    #     df_out = df[df['inside_eddy'] == 0]
    #     df_peri = df[df['inside_eddy'] == 1]
    #     df_core = df[df['inside_eddy'] == 2]

    #     # print(df_core['lon'].mean())
    #     # print(type(df_core['lon'].mean()))
    #     lon_center = df_core['lon'].mean()#.compute()
    #     lat_center = df_core['lat'].mean()#.compute()

    #     # Calculate squared distances from the eddy center 
    #     df_out['squared_distance'] = (df_out['lon'] - lon_center) ** 2 + (df_out['lat'] - lat_center) ** 2
    #     df_out_sampled = df_out.nsmallest(self.n_min, 'squared_distance')

    #     df_peri_sampled = df_peri.sample(frac=frac, replace=False, random_state=42)
    #     df_core_sampled = df_core.sample(frac=frac, replace=False, random_state=42)

    #     df_sampled = dd.concat([df_core_sampled, df_peri_sampled, df_out_sampled])

    #     return df_sampled

    
    # # # Note: df_obs is a dask dataframe containing containing only 
    # def random_sample_eddy_class_obs(self, df:dd.DataFrame, class_label:int, frac:float) -> dd.DataFrame:

    #     df_class = df[df['inside_eddy'] == class_label]
    #     df_class_sampled = df_class.groupby('obs').apply(lambda x: x.sample(frac=frac, replace=False, random_state=42), meta=df_class).reset_index(drop=True)
    #     return df_class_sampled
    
    # def sample_outside_obs(self, df:dd.DataFrame) -> dd.DataFrame:
    #     def sample_group(df_group):
    #         df_out = df_group[df_group['inside_eddy'] == 0]
    #         df_core = df_group[df_group['inside_eddy'] == 2]

    #         lon = df_core['lon'].mean()
    #         lat = df_core['lat'].mean()

    #         # Calculate squared distances from the eddy center 
    #         df_out['squared_distance'] = (df_out['lon'] - lon) ** 2 + (df_out['lat'] - lat) ** 2

    #         return df_out.nsmallest(self.n_min, 'squared_distance')
        
    #     df_sampled = df.groupby('obs').apply(sample_group, meta=df).reset_index(drop=True)
    #     return df_sampled

    
    # def get_eddy_center_positions(self, df:dd.DataFrame):
    #     df_core = df[df['inside_eddy'] == 2]

    #     df_obs = df_core.groupby('obs')
    #     lons = df_obs['lon'].mean().compute().values
    #     lats = df_obs['lat'].mean().compute().values

    #     return lons, lats
    
    # def sample_outside_obs(self, df_out:dd.DataFrame, center_lons, center_lats): 
    #     #obs_arr = np.arange(0, self.Nobs, 1, dtype=int)
        
    #     closest_indices = np.zeros((self.Nobs, self.n_min), dtype=int)

    #     for obs in range(self.Nobs):
    #         df_obs = df_out[df_out['obs'] == obs]
    #         center_lon = center_lons[obs]
    #         center_lat = center_lats[obs]

    #         # Calculate distances
    #         distances_squared = (df_obs['lon'] - center_lon)**2 + (df_obs['lat'] - center_lat)**2

    #         # Get indices of the n_min closest points
    #         closest_indices[obs, :] = distances_squared.nsmallest(self.n_min).index.values.astype(int)


    #     df_out_sampled = df_out.loc[closest_indices.flatten()]

    #     return df_out_sampled

    def sample_observations(self):
        self.n_min = self.get_nmin(self.ds)
        self.Ntraj = self.ds.dims['trajectory']
        self.Nobs = self.ds.dims['obs']

        df = self.ds.to_dask_dataframe()

        df_list = []

        for obs in range(self.Nobs):
            df_obs = df[df['obs'] == obs].compute()
            df_list.append(self.sample_loop(df_obs))

            if obs % 48 == 0:
                print(f'Sampling on {obs*100/self.Nobs}%')

        df_sampled = pd.concat(df_list)
        return df_sampled.reset_index(drop=True)
    # def sample_observations(self):
    #     self.n_min = self.get_nmin(self.ds)
    #     self.Ntraj = self.ds.dims['trajectory']
    #     self.Nobs = self.ds.dims['obs']

    #     frac = self.n_min / self.Ntraj

    #     #df = self.get_dataframe_repartitioned_by_obs(self.ds)
    #     #test = df.get_partition(0).compute()

    #     df = self.ds.to_dask_dataframe()
    #     df = df.set_index('obs')

    #     df_sampled = df.groupby(df.index).apply(self.sample_per_group, frac=frac, meta=df)#.reset_index(drop=True)

    #     return df_sampled
    
    # def sample_observations(self) -> dd.DataFrame:
    #     self.n_min = self.get_nmin(self.ds)
    #     self.Ntraj = self.ds.dims['trajectory']
    #     self.Nobs = self.ds.dims['obs']

    #     frac = self.n_min / self.Ntraj

    #     df = self.ds.to_dask_dataframe()
    #     #print(df.get_partition(1)["obs"].compute().values)
    #     #print(len(df.get_partition(1)["obs"].compute().values))
    #     df_core = self.random_sample_eddy_class_obs(df, class_label=2, frac=frac)
    #     df_peri = self.random_sample_eddy_class_obs(df, class_label=1, frac=frac)

    #     # OLD
    #     # center_lons, center_lats = self.get_eddy_center_positions(df)
    #     # df_out = df[df['inside_eddy'] == 0]
    #     # df_out_sampled = self.sample_outside_obs(df_out, center_lons, center_lats)

    #     df_out_sampled = self.sample_outside_obs(df)

    #     df_sampled = dd.concat([df_core, df_peri, df_out_sampled], axis=0)

    #     return df_sampled
    
if __name__ == '__main__':

    ## Complete data preprocessing 
    # Real data
    load_folder = '/storage/shared/oceanparcels/output_data/data_Arjen/'
    file_name = 'particles_2020-01-01.zarr'
    file_path = os.path.join(load_folder, file_name)

    #------------------------------------------------------------------------------------------------------
    # Test data

    # load_folder = '/nethome/6281281/Thesis/Data'
    # file_name = 'traj_preprocessed_2020-01-01.nc'
    # file_path = os.path.join(load_folder, file_name)

    #from functions import sample_traj

    #------------------------------------------------------------------------------------------------------
    ds = xr.open_mfdataset(file_path)
    #print(ds.isel(obs=0).inside_eddy.values)
    #ds = sample_traj(ds, 1000) # DELETE
    #ds = ds.sel(obs=slice(0, 10))

    #print(np.unique(ds.isel(obs=0).inside_eddy.values))

    ## Approach 1
    # Chunk so each partition corresponds to a single obs value,
    # while keeping the trajectory dimension in a single chunk.
    # ds = ds.chunk({"obs": 1})
    # ds = ds.sel(obs=slice(0, 10))
    # df = ds.to_dask_dataframe()

    ## Approach 2
    # Nobs = int(ds.sizes['obs'])
    # df = ds.to_dask_dataframe()
    # df = df.set_index('obs')
    #df = df.repartition(divisions=list(range(Nobs+1)), force=True)  # one partition per obs
    
    # df is sorted on 'obs' index (at least after compute)
    #df = df.compute()


    #print("npartitions:", df.npartitions)  # expect == ds.sizes['obs']

    # Inspect a few partitions to confirm each has a single obs value
    #print(df.get_partition(0).index.compute().values)
        

    

    # ds2 = ds.unify_chunks()

    sampler = observationSampler(ds)
    df_sampled = sampler.sample_observations()#.compute()
    #df_sampled = df_sampled.reset_index(drop=True)
    df_sampled.to_parquet('/nethome/6281281/Thesis/Data/obs_preprocessed_2020-01-01.parquet')

    # print(df_sampled.known_divisions)
    # print(df_sampled.divisions)
    # print(df_sampled.npartitions)
    # #df_sampled = df_sampled.compute()
    # df2 = df_sampled.reset_index(drop=True).repartition(npartitions=df_sampled.npartitions)

    # print(df2.known_divisions)
    # print(df2.divisions)
    # print(df2.npartitions)

    # save_folder = '/nethome/6281281/Thesis/Data/'

    #df_sampled.to_parquet(save_folder + 'obs_test_2020-01-01.parquet')