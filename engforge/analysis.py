import attr
from engforge.configuration import forge, Configuration
from engforge.components import Component
from engforge.tabulation import TabulationMixin, DataframeMixin
from engforge.system import System
from engforge.typing import *
from engforge.reporting import *
from engforge.attr_plotting import PlottingMixin


# import datetime
import os
from uuid import uuid4

import random
import attrs

from contextlib import contextmanager
import inspect

list_check = attrs.validators.instance_of(list)


def make_reporter_check(type_to_check):
    def reporter_type_check(inst, attr, value):
        if not isinstance(value, list):
            raise ValueError("must be a list!")

        if not all([isinstance(v, type_to_check) for v in value]):
            raise ValueError("must be a list of type {value.__name__}!")

    return reporter_type_check


@forge
class Analysis(Configuration, TabulationMixin, PlottingMixin, DataframeMixin):
    """Analysis takes a system and many reporters, runs one of the system's verbs, then makes its
    plots and hands the results to its reporters.

    run() runs the verb (solve by default), then make_plots() and report_results()
    make_plots() makes plots from the analysis, and stores figure
    report_results() writes to reporters
    """

    # TODO: generate pdf with tables ect.

    system: System = attrs.field()
    table_reporters: list = attrs.field(
        factory=list, validator=make_reporter_check(TableReporter)
    )
    plot_reporters: list = attrs.field(
        factory=list, validator=make_reporter_check(PlotReporter)
    )

    _stored_plots: dict = attrs.field(factory=dict)
    _uploaded = False

    show_plots: bool = attrs.field(default=True)

    @property
    def uploaded(self):
        return self._uploaded

    def run(self, verb="solve", revert=True, **inputs):
        """run `verb` (``eval``, ``solve``, ``search`` or ``simulate``) on the system with the inputs,
        then make the plots and report the results. Returns the verb's Result.

        :param revert: put the system back when the verb ends (default True)
        """
        self.info(f"running analysis {self.identity} with {verb} {inputs}")
        out = getattr(self.system, verb)(revert=revert, **inputs)

        self._stored_plots = {}
        self.make_plots(analysis=self, store_figures=self._stored_plots)
        self.report_results()
        return out

    def cli(self, args=None):
        """Command-line entry point for this analysis — JSON input sets in,
        a run out. Put this at the bottom of your analysis script::

            if __name__ == "__main__":
                MyAnalysis(system=MySystem()).cli()

        Then from a shell::

            python my_analysis.py --input-json inputs.json --set a=2 \\
                --set "comp.y=[1,2,3]" --save-mode sparse

        The JSON file carries the input matrix (flat, or sectioned with
        ``inputs`` / ``settings`` / ``sequence`` — see
        ``engforge.inputs.load_input_sets``); ``--set`` overrides win over the
        file. ``--list-inputs`` reflects the system's available input fields.

        :param args: argv list for testing (None -> sys.argv)
        :return: the run's Result, or None for --list-inputs
        """
        import argparse

        from engforge.inputs import load_input_sets, parse_set_overrides
        from engforge.problem_context import save_modes

        doc = (self.__class__.__doc__ or "").strip().splitlines()
        parser = argparse.ArgumentParser(
            prog=self.classname.lower(),
            description=doc[0] if doc else f"run {self.identity}",
        )
        parser.add_argument(
            "--input-json",
            metavar="PATH",
            help="JSON input-set file: flat {key: value|[values]} or sectioned "
            "{inputs, settings, sequence}; a comma key ('a,b') declares a "
            "jointly-varying group with rows as lists",
        )
        parser.add_argument(
            "--set",
            action="append",
            default=[],
            dest="overrides",
            metavar="KEY=VALUE",
            help="set one input (JSON-parsed value, repeatable; overrides the file)",
        )
        parser.add_argument(
            "--save-mode", choices=save_modes, help="row recording mode"
        )
        parser.add_argument(
            "--verb",
            choices=("eval", "solve", "search", "simulate"),
            default=None,
            help="what to run at each point (default solve, or the file's 'verb' setting; simulate "
            "takes --set dt=.. --set endtime=..)",
        )
        parser.add_argument(
            "--keep",
            action="store_true",
            help="keep what the run changed on the system (default: put it back)",
        )
        parser.add_argument(
            "--no-plots", action="store_true", help="skip plot display"
        )
        parser.add_argument(
            "--list-inputs",
            action="store_true",
            help="print the system's input fields and exit",
        )
        opts = parser.parse_args(args)

        if opts.list_inputs:
            sys_ = self.system
            print(f"{sys_.identity} inputs:")
            for k, f in sorted(sys_.input_fields().items()):
                typ = getattr(f.type, "__name__", f.type)
                print(f"  {k}: {typ} = {getattr(sys_, k, f.default)!r}")
            for k in sorted(sys_.slots_attributes()):
                print(f"  {k}: <slot> = {getattr(sys_, k, None)!r}")
            return None

        inputs, settings, sequence = {}, {}, None
        if opts.input_json:
            sets = load_input_sets(opts.input_json)
            inputs = sets["inputs"]
            settings = sets["settings"]
            sequence = sets["sequence"]
        inputs.update(parse_set_overrides(opts.overrides))

        if opts.save_mode:
            settings["save_mode"] = opts.save_mode
        if sequence is not None:
            settings["sequence"] = sequence
        if opts.no_plots:
            self.show_plots = False

        # the file may name the verb and whether to keep; the command line wins. Pull both out of
        # the sets first (unconditionally, so they never reach run() twice), then let the flags win.
        file_verb = settings.pop("verb", None) or inputs.pop("verb", None)
        file_revert = settings.pop("revert", None)
        if file_revert is None:
            file_revert = inputs.pop("revert", True)
        verb = opts.verb or file_verb or "solve"
        revert = False if opts.keep else file_revert
        return self.run(verb=verb, revert=revert, **inputs, **settings)

    def report_results(self):
        self.info(f"report results")

        for tbl_reporter in self.table_reporters:
            try:
                tbl_reporter.upload(self)
            except Exception as e:
                self.error(e, "issue in {tbl_reporter}")

        for plt_reporter in self.plot_reporters:
            try:
                plt_reporter.upload(self)
            except Exception as e:
                self.error(e, "issue in {plt_reporter}")

        if self.show_plots:
            self.info(f"showing plots {len(self.stored_plots)}")
            for figkey, fig in self.stored_plots.items():
                self.info(f"showing {figkey}")
                try:
                    fig.show()
                except Exception as e:
                    self.error(e, f"issue showing {figkey}")

        self._uploaded = True

    @property
    def dataframe(self):
        # TODO: join with analysis dataframe
        return self.system.dataframe

    # Plotting & Report Methods:


#     @property
#     def _report_path(self):
#         """Add some name options that work into ClientInfoMixin"""
#
#         if (
#             self.namepath_mode == "both"
#             and self.mode == "iterator"
#             and isinstance(self.component_iterator, Component)
#         ):
#             return os.path.join(
#                 self.namepath_root,
#                 f"{self.name}",
#                 f"{self.component_iterator.name}",
#             )
#         elif (
#             self.namepath_mode == "iterator"
#             and self.mode == "iterator"
#             and isinstance(self.component_iterator, Component)
#         ):
#             return os.path.join(
#                 self.namepath_root, f"{self.component_iterator.name}"
#             )
#         else:
#             if self.name != "default":
#                 return os.path.join(
#                     self.namepath_root, f"{self.classname.lower()}_{self.name}"
#                 )
#             return os.path.join(self.namepath_root, f"{self.classname.lower()}")

# @property
# def component_iterator(self) -> ComponentIterator:
#     """Override me!"""
#     return self.iterator

#     def reset_analysis(self):
#         self.reset_data()
#         self._solved = False
#         self.run_id = None

#     def gsync_results(self, filename="Analysis", meta_tags=None):
#         """Syncs All Variable Tables To The Cloud"""
#         with self.drive.context(
#             filepath_root=self.local_sync_path, sync_root=self.cloud_sync_path
#         ) as gdrive:
#             with self.drive.rate_limit_manager(
#                 self.gsync_results, 6, filename=filename, meta_tags=meta_tags
#             ):
#                 old_sleep = gdrive._sleep_time
#                 gdrive.reset_sleep_time(max(old_sleep, 1.0))
#
#                 gpath = gdrive.sync_path(self.local_sync_path)
#
#                 self.debug(f"saving as gsheets {gpath}")
#                 parent_id = gdrive.get_gpath_id(gpath)
#                 # TODO: delete old file if exists
#
#                 gdrive.sleep(12 * random.random())
#
#                 gdrive.cache_directory(parent_id)
#                 gdrive.sleep()
#
#                 # Remove items with same name in parent dir
#                 parent = gdrive.item_nodes[parent_id]
#                 parent.remove_contents_with_title(filename)
#
#                 df = self.joined_dataframe
#
#                 # Make the new sheet
#                 sht = gdrive.gsheets.create(filename, folder=parent_id)
#                 gdrive.sleep(2 * (1 + gdrive.time_fuzz * random.random()))
#
#                 wk = sht.add_worksheet(filename)
#                 gdrive.sleep(2 * (1 + gdrive.time_fuzz * random.random()))
#
#                 wk.rows = df.shape[0]
#                 gdrive.sleep(2 * (1 + gdrive.time_fuzz * random.random()))
#
#                 wk.set_dataframe(df, start="A1", fit=True)
#                 gdrive.sleep(2 * (1 + gdrive.time_fuzz * random.random()))
#
#                 for df_result in self.variable_tables:
#                     df = df_result["df"]
#                     conf = df_result["conf"]
#
#                     if meta_tags is not None and type(meta_tags) is dict:
#                         for tag, value in meta_tags.items():
#                             df[tag] = value
#
#                     gdrive.sleep(2 * (1 + gdrive.time_fuzz * random.random()))
#                     wk = sht.add_worksheet(conf.displayname)
#                     gdrive.sleep(2 * (1 + gdrive.time_fuzz * random.random()))
#
#                     wk.rows = df.shape[0]
#                     gdrive.sleep(2 * (1 + gdrive.time_fuzz * random.random()))
#
#                     wk.set_dataframe(df, start="A1", fit=True)
#                     gdrive.sleep(2 * (1 + gdrive.time_fuzz * random.random()))
#
#                 sht.del_worksheet(sht.sheet1)
#                 gdrive.sleep(2 * (1 + gdrive.time_fuzz * random.random()))
#
#                 # TODO: add in dataframe dict with schema sheename: {dataframe,**other_args}
#                 self.info(
#                     "gsheet saved -> {}".format(os.path.join(gpath, filename))
#                 )
#
#                 gdrive.reset_sleep_time(old_sleep)

#     @property
#     def columns(self):
#         if self.solved:
#             return list(self.joined_dataframe)
#         else:
#             return []
#
#     def plot(self, x, y, kind="line", **kwargs):
#         """
#         A wrapper for pandas dataframe.plot
#         :param grid: set True if input is not False
#         """
#
#         # TODO: Add a default x iterator for what is iterated in analysis!
#
#         if "grid" not in kwargs:
#             kwargs["grid"] = True
#
#         if isinstance(y, (list, tuple)):
#             old_y = set(y)
#             y = list([yval for yval in y if yval in self.dataframe.columns])
#             rmv_y = set.difference(old_y, set(y))
#             if rmv_y:
#                 self.warning(f"vars not found: {rmv_y}")
#
#         if self.solved and y:
#             df = self.dataframe
#             return df.plot(x=x, y=y, kind=kind, **kwargs)
#         elif y:
#             self.warning("not solved yet!")
#         elif self.solved:
#             self.warning("bad input!")
