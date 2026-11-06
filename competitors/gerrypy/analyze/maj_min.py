import numpy as np
import pandas as pd
import sys

sys.path.append(".")
from constants import VapCol
from data.demo_df import DemoDataFrame
from data.partition import Partition


def cvap(col: VapCol, subregion: list[int], demo_df: DemoDataFrame) -> int:
    """Returns the size of the voting age population of citizens from
    VapCol col in the subregion in demo_df.

    Args:
        col (VapCol): Name of citizen voting age population column in
            the demo_df
        subregion (list[int]): List of cgu indices of the subregion in
            the demo_df
        demo_df (DemoDataFrame): Dataframe of demographic data
    """
    return demo_df.loc[subregion, col].sum()


def cvap_prop(
    col: VapCol, subregion: list[int], demo_df: DemoDataFrame
) -> float:
    """Returns the proportion of the voting age population of citizens
    from VapCol col in the subregion in demo_df.

    Args:
        col (VapCol): Name of citizen voting age population column in
            the demo_df
        subregion (list[int]): List of cgu indices of the subregion in
            the demo_df
        demo_df (DemoDataFrame): Dataframe of demographic data
    """
    return cvap(col, subregion, demo_df) / cvap("VAP", subregion, demo_df)


# Maps an election column to its opponent column for majority determination.
# R-columns → corresponding D-column; D-columns → corresponding R-column.
_ELECTION_OPPONENT = {
    "PRE20R": "PRE20D", "PRE20D": "PRE20R",
    "PRE16R": "PRE16D", "PRE16D": "PRE16R",
    "GOV22R": "GOV22D", "GOV22D": "GOV22R",
    "GOV18R": "GOV18D", "GOV18D": "GOV18R",
    "USS18R": "USS18D", "USS18D": "USS18R",
    "PRES16R": "PRES16D", "PRES16D": "PRES16R",
    "G20PRERTRU": "G20PREDBID", "G20PREDBID": "G20PRERTRU",
    "G24PRERTRU": "G24PREDHAR", "G24PREDHAR": "G24PRERTRU",
}


def is_maj_cvap(
    col: VapCol, subregion: list[int], demo_df: DemoDataFrame
) -> bool:
    """Returns whether the district defined by subregion is a majority
    district for col.  For election columns this means col received more
    votes than its opponent; for demographic columns this means
    col/VAP > 0.5.

    Args:
        col (VapCol): Column name in demo_df
        subregion (list[int]): List of cgu indices of the subregion
        demo_df (DemoDataFrame): Dataframe of demographic data
    """
    if col in _ELECTION_OPPONENT:
        opp = _ELECTION_OPPONENT[col]
        return (
            demo_df.loc[subregion, col].sum()
            > demo_df.loc[subregion, opp].sum()
        )
    return cvap_prop(col, subregion, demo_df) > 0.5


def cvap_props(
    col: VapCol, partition: Partition, demo_df: DemoDataFrame
) -> list[float]:
    """Returns the proportions of the voting age population of citizens
    from VapCol col in the districts of partition.

    Args:
        col (VapCol): Name of citizen voting age population column in
            the demo_df
        partition (Partition): Partition of the state
        demo_df (DemoDataFrame): Dataframe of demographic data
    """
    return [
        cvap_prop(col, district_subregion, demo_df)
        for district_subregion in partition.get_parts().values()
    ]


# TODO: Maybe merge these two props functions so they both check for zeros in the denominator


def cvap_props_cgus(col: VapCol, demo_df: DemoDataFrame) -> list[float]:
    """Returns the proportions of the voting age population of citizens
    from VapCol col in the cgus of demo_df. For any cgus with zero
    voting age population, the proportion returned is 0.

    Args:
        col (VapCol): Name of citizen voting age population column in
            the demo_df
        demo_df (DemoDataFrame): Dataframe of demographic data
    """
    vap = demo_df["VAP"].to_numpy()
    return list(demo_df[col].to_numpy() / np.where(vap == 0, 1, vap))


def n_maj_cvap(
    col: VapCol, partition: Partition, demo_df: DemoDataFrame
) -> int:
    """Returns the total number of districts in partition for which the
    citizens of VapCol col form a majority.

    Args:
        col (VapCol): Name of citizen voting age population column in
            the demo_df
        partition (Partition): Partition of the state
        demo_df (DemoDataFrame): Dataframe of demographic data
    """
    return sum(
        int(is_maj_cvap(col, district_subregion, demo_df))
        for district_subregion in partition.get_parts().values()
    )


def vote_share(
    col: VapCol, subregion: list[int], demo_df: DemoDataFrame
) -> float:
    """Returns col's share of the vote/population in subregion: for
    election columns, the two-party vote share col / (col + opponent); for
    other columns, the cvap proportion col / VAP.

    Args:
        col (VapCol): Column name in demo_df
        subregion (list[int]): List of cgu indices of the subregion
        demo_df (DemoDataFrame): Dataframe of demographic data
    """
    if col in _ELECTION_OPPONENT:
        opp = _ELECTION_OPPONENT[col]
        col_votes = demo_df.loc[subregion, col].sum()
        opp_votes = demo_df.loc[subregion, opp].sum()
        return col_votes / (col_votes + opp_votes)
    return cvap_prop(col, subregion, demo_df)


def n_above_threshold(
    col: VapCol,
    partition: Partition,
    demo_df: DemoDataFrame,
    threshold: float,
) -> int:
    """Returns the number of districts in partition where col's vote/
    population share (see vote_share) exceeds threshold. Use threshold=0.5
    for a bare majority, or e.g. 0.55 for a "safe seat" margin.

    Args:
        col (VapCol): Column name in demo_df
        partition (Partition): Partition of the state
        demo_df (DemoDataFrame): Dataframe of demographic data
        threshold (float): Minimum vote/population share to count a district
    """
    return sum(
        int(vote_share(col, district_subregion, demo_df) > threshold)
        for district_subregion in partition.get_parts().values()
    )
