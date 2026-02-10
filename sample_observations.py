## NOT TESTED. IF IT DOESN'T WORK, SWITCH BACK TO FOR-LOOP APPROACH. 
import dask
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

    # def sample_loop(self, df:pd.DataFrame):
    #     df_out = df[df['inside_eddy'] == 0]
    #     df_peri = df[df['inside_eddy'] == 1]
    #     df_core = df[df['inside_eddy'] == 2]

    #     # print(df_core['lon'].mean())
    #     # print(type(df_core['lon'].mean()))
    #     lon_center = df_core['lon'].mean()
    #     lat_center = df_core['lat'].mean()

    #     # Calculate squared distances from the eddy center 
    #     df_out = df_out.assign(squared_distance=(df_out['lon'] - lon_center) ** 2 + (df_out['lat'] - lat_center) ** 2)
    #     df_out_sampled = df_out.nsmallest(self.n_min, 'squared_distance').drop(columns=['squared_distance'])

    #     df_peri_sampled = df_peri.sample(n=self.n_min, replace=False, random_state=42)
    #     df_core_sampled = df_core.sample(n=self.n_min, replace=False, random_state=42)

    #     df_sampled = pd.concat([df_core_sampled, df_peri_sampled, df_out_sampled])

    #     return df_sampled
    
    def sample_per_partition(self, df:pd.DataFrame, frac:float):
        df_out = df[df['inside_eddy'] == 0]
        df_peri = df[df['inside_eddy'] == 1]
        df_core = df[df['inside_eddy'] == 2]

        # print(df_core['lon'].mean())
        # print(type(df_core['lon'].mean()))
        lon_center = df_core['lon'].mean()#.compute()
        lat_center = df_core['lat'].mean()#.compute()

        # Calculate squared distances from the eddy center 
        df_out = df_out.assign(squared_distance=(df_out['lon'] - lon_center) ** 2 + (df_out['lat'] - lat_center) ** 2)
        # print(df_out.divisions)
        # df_out = df_out.nsmallest(self.n_min, 'squared_distance')
        # print(df_out.known_divisions)
        df_out_sampled = df_out.nsmallest(self.n_min, 'squared_distance')
        #print(df_out_sampled.known_divisions)

        df_out_sampled = df_out_sampled.drop(columns=['squared_distance'])
        df_peri_sampled = df_peri.sample(frac=frac, replace=False, random_state=42)
        #print(df_peri_sampled.known_divisions)
        df_core_sampled = df_core.sample(frac=frac, replace=False, random_state=42)
        #print(df_core_sampled.known_divisions)

        df_sampled = pd.concat([df_core_sampled, df_peri_sampled, df_out_sampled])

        return df_sampled

    # def sample_observations(self):
    #     self.n_min = self.get_nmin(self.ds)
    #     self.Ntraj = self.ds.dims['trajectory']
    #     self.Nobs = self.ds.dims['obs']

    #     df = self.ds.to_dask_dataframe()

    #     df_list = []

    #     for obs in range(self.Nobs):
    #         df_obs = df[df['obs'] == obs].compute()
    #         df_list.append(self.sample_loop(df_obs))

    #         if obs % 48 == 0:
    #             print(f'Sampling on {obs*100/self.Nobs}%')

    #     df_sampled = pd.concat(df_list)
    #     return df_sampled.reset_index(drop=True)

    def sample_observations(self):
        self.n_min = self.get_nmin(self.ds)
        self.Ntraj = self.ds.dims['trajectory']
        self.Nobs = self.ds.dims['obs']

        frac = self.n_min / self.Ntraj

        df = self.get_dataframe_repartitioned_by_obs(self.ds)
        #test = df.get_partition(0).compute()

        #df = self.ds.to_dask_dataframe()
        #df = df.set_index('obs')

        #df_sampled = df.groupby(df.index).apply(self.sample_per_group, frac=frac, meta=df)#.reset_index(drop=True)
        #print(df.loc[0].compute())

        df_sampled = df.map_partitions(self.sample_per_partition, frac=frac, meta=df)

        #df_sampled = self.sample_per_group(df.loc[0], frac=frac)

        return df_sampled
    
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
    df_sampled = sampler.sample_observations().compute()
    df_sampled.to_parquet('/nethome/6281281/Thesis/Data/_obs_preprocessed_2020-01-01.parquet')


    #df_sampled.visualize(filename='sample_observations_task_graph.svg')
    #df_sampled.dask.visualize(filename='sample_observations.svg')
    #print(df_sampled.index)
    #df_sampled = df_sampled.reset_index(drop=True)
    #df_sampled.to_parquet('/nethome/6281281/Thesis/Data/obs_preprocessed_2020-01-01.parquet')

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