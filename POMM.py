'''
 This python library contains functions for deriving POMM from observed seqeunces
 Useful concepts

   state vector: specifies symbols associated with the states.
       The first is the start state 0, and the second is the end state -1, and the results are the other states. 
       for example, S = [0, -1, 'A', 'B', 'A'] 
   transition probability P of the state vectors. 
       This specifes the transition probabilities between the states. 

 Written by Dezhe Jin, Department of Physics, Penn State, dzj2@psu.edu, 9/9/2015, updated 4/14/2022, 12/10/2025, 3/27/2026 

 Updates
    2025-12-10  plotTransitionDiagram(S,P,Pcut=0.01,filenameDot='temp.dot',filenamePDF='temp.pdf',removeUnreachable=False,markedStates=[],labelStates=0)
                    changd output to PDF instead of PS file format. filenamePDF='temp.pdf'
                
                getNumericalSequencesNonRepeat(seqs,syllableLabels)
                    changed return. Now returns numericSeqs, repeatNumSeqs, Syms, Syms2
                    Here Syms is a dictionary converting syms to numerics, and Syms2 converts numerics to syms. 
                    
    2026-03-27  Major update on NGramPOMMSearch, which infers POMM from observed sequences. 
    
    2026-06-04  Major update on BWPOMMC. Corrected bugs. Increased the default number of BW restarts to 200; multiple restarts are important for obtaining the correct transition matrix P. 
                Use pValue = 0.01 for stability of POMMs inferred. 
                
    2026-06-17  getNumericalSequencesNonRepeatCreateSyllableLabels(seqs)
                    This creates syllableLabels from seqs. If a symbol repeats n times, a new syllable label s_n is created. 
                    Returns numericSeqs, syllableLabels, Syms, Syms2
                    
    2026-06-22  Minor change in NGramPOMMSearch. Use pVaule+0.01 as the intermediate pValue when merging states. When deleting states, pValue is used. 
                This reduces fluctations that make the final model unsable to pass pValue test. 
                
    2026-07-09  Minor change in BWPOMMC. Removed sparcisity control.
    
    2026-07-22  Major update on NGramPOMMSearch. Now the inference is entirely based on state merging. No Baum-Welch algorithm is used. 
    
    2026-12-26  NGramPOMMSearch now refits the transition probabilities with Baum-Welch after every merge, before the merged 
                model is tested (refitAfterMerge=True). Each refit is one run that starts from the merged model,
                not a set of random restarts, and keeps its connections. In the pairwise stage the refitted pairs are sampled 
                in the order of likelihood, and the first acceptable pair is merged. Set refitAfterMerge=False for the old search. 
    2026-12-27  NGramPOMMSearch uses pValue+0.005 for all merging, now including the pairwise stage, which used pValue. 
                The finished model is then judged at pValue on fresh samples; the returned pv, PBs and PbT are from that test. 
    2026-12-28  NGramPOMMSearch lowers the merging threshold in steps (mergeSteps, default 0.9, 0.5, 0.2, 0.05, then pValue), 
                so that merges that hardly change the model are made first. This gives smaller models. mergeSteps=() merges at 
                pValue only. The pairwise stage now makes several merges per symbol from one set of refits, and rests symbols 
                without an acceptable pair until a sweep merges nothing. 
    2026-12-30  The null distribution of P_b is now exact (nullSampler='exact', the default). The earlier sampler recorded 
                paths below 1e-5 as if they had ended, while the observed P_b used exact probabilities, so true models were 
                rejected too often and models kept states they did not need. Merges are first tested on 500 samples, and more 
                are added only while p is close to the threshold (earlyLooks). nullSampler='enumeration' gives the old test. 
                Checkpoints of unfinished searches made with the old test cannot be continued with the new one. 
                It runs in single precision (exactPrecision), with identical results on every machine. 
                Merging now starts from the shortest n-gram model with p >= 0.5 (ngramPValue) instead of the first 
                acceptable one, because a model that barely passes leaves no room for merging. ngramPValue=0 gives the old rule. 
    
    
   
'''

import subprocess
from subprocess import call
import numpy as np
from numpy.random import rand, seed
import random
from datetime import datetime
import time
import tempfile
from multiprocessing import Pool
import ctypes
import copy
from scipy.stats import chisquare, ks_2samp
import matplotlib.pyplot as plt
# trigger core fonts for PDF backend
plt.rcParams["pdf.use14corefonts"] = True
# trigger core fonts for PS backend
plt.rcParams["ps.useafm"] = True
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram, to_tree
from scipy.spatial.distance import pdist, squareform
import pickle
from numpy.random import multinomial
import scipy.stats.distributions as dist
from functools import lru_cache
import os
import sys
import json
import threading
import hashlib
from sklearn.decomposition import TruncatedSVD
from sklearn.utils.extmath import randomized_svd        
from scipy.sparse import csr_matrix
from scipy import sparse
from scipy.sparse.linalg import splu
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
is_mac = (sys.platform == "darwin")

# C-only build: no GPU/Metal selection.


# Number of available CPUs

nCPU = os.cpu_count() or 1
nProc = nCPU - 1 if nCPU > 1 else 1

#import rpy2.robjects as robjects   # for Fisher exact test
#import rpy2.robjects.numpy2ri
#rpy2.robjects.numpy2ri.activate()

# load the C program library. 
lib = ctypes.CDLL(str(Path(__file__).resolve().parent / "libPOMM.so"))


# PARAMETERS
betaTotalVariationDistance = 0.2    # the factor for modifying the sequence completeness adding the total 
                                    # variation distance, to include the effects of transition probability dependent context dependence
                                    # set this to 0, it becomes pure sequence completeness. 
pValue = 0.01                       # p-value for accepting POMM based on the distributiuon of Pb.      
nSamples = 10000                    # number of samples for getting pv from the Pbeta distribution.     

# Null distribution of P_b used by every model test.
#   'exact'       (default) sequences are simulated from the model and each distinct one is scored by its
#                 exact probability, with the same C code as the observed sequences.
#   'enumeration' the sampler used until 2026-12-29. Paths below 1e-5 were recorded as if they had ended,
#                 so true models were rejected too often. Kept only to reproduce earlier results.
nullSampler = os.environ.get("POMM_NULL_SAMPLER", "exact").lower()
exactPrecision = "single"           # 'single' gives identical results on every machine, 'double' keeps more digits.
exactMaxSequenceLength = 10000      # simulated sequences longer than this are scored as probability 0
pbTieTolerance = 1e-6               # null P_b <= observed P_b + tolerance counts toward the p-value
# A merge is first tested on few samples; more are added up to nSample only while p is too close to the
# threshold to tell. At each look the chance of a wrong early decision is at most earlyDecisionError.
earlyLooks = (500, 2000)
earlyDecisionError = 1e-3
DEFAULT_STAGE4_SCHEDULE = "G1c"
DEFAULT_STAGE4_FIRST_PASS = "G5a"
STAGE4_FIRST_PASS_CAPS = {"G5a": 5000, "G5b": 2500, "G5c": 1000, "G5d": 2000}
# Cumulative interim draws only. The final look is always nSample.
STAGE4_SCHEDULES = {
    "baseline": earlyLooks,
    "G1a": (500, 2000, 5000),
    "G1b": (500, 2000, 4000, 7000),
    "G1c": (250, 1000, 2500, 5000),
}

pTolence = 1e-6                     # smallest transition probability.                      
                                    
#print('In POMM, the total variation distance is weighted with the factor betaTotalVariationDistance=',betaTotalVariationDistance)
#print('In POMM, pValue is set to ',pValue)


_automaticPOMMBackends = None


def selectPOMMBackends(refresh=False):
    """C-only build: every stage uses the portable C backend."""
    global _automaticPOMMBackends
    if _automaticPOMMBackends is not None and not refresh:
        return _automaticPOMMBackends.copy()

    selected = {
        "samplingBackend": "c",
        "samplingDevice": None,
        "sequenceBackend": "c",
        "sequenceDevice": None,
        "bwBackend": "c",
        "bwDevice": None,
        "reason": "C-only build (GPU/Metal disabled)",
    }

    _automaticPOMMBackends = selected
    return selected.copy()

def _resolvePOMMBackends(
    samplingBackend, samplingDevice, sequenceBackend, sequenceDevice,
    bwBackend, bwDevice, announce=False
):
    requested_auto = any(
        str(backend).lower() == "auto"
        for backend in (samplingBackend, sequenceBackend, bwBackend)
    )
    if not requested_auto:
        return (
            samplingBackend, samplingDevice, sequenceBackend, sequenceDevice,
            bwBackend, bwDevice,
        )

    automatic = selectPOMMBackends()
    if str(samplingBackend).lower() == "auto":
        samplingBackend = automatic["samplingBackend"]
        samplingDevice = automatic["samplingDevice"]
    if str(sequenceBackend).lower() == "auto":
        sequenceBackend = automatic["sequenceBackend"]
        sequenceDevice = automatic["sequenceDevice"]
    if str(bwBackend).lower() == "auto":
        bwBackend = automatic["bwBackend"]
        bwDevice = automatic["bwDevice"]

    if announce:
        print(
            'POMM backends: '
            f'sampling={samplingBackend}'
            f'{f"/{samplingDevice}" if samplingDevice else ""}, '
            f'sequence={sequenceBackend}'
            f'{f"/{sequenceDevice}" if sequenceDevice else ""}, '
            f'Baum-Welch={bwBackend} ({automatic["reason"]})'
        )
    return (
        samplingBackend, samplingDevice, sequenceBackend, sequenceDevice,
        bwBackend, bwDevice,
    )

    
"""

    List of all functions

    NGramPOMMSearch
   
        Default POMM inferenece method
   
        Construct POMM using n-gram model.
        Successively build n-gram transition models, and test for Pbeta significance.
        Then merge states. 
   
        S, P, pv, PBs, PbT = NGramPOMMSearch(osIn, pValue=Pvalue, Pcut=0.001, stateMergeParam=[1, 0.1, 0.1], nSample = 10000, ngramStart = 1, fnSave=None):

        Inputs: 
        
        osIn    - list of observed sequences. Symbols must be 1,2,...,n, where n is the number of symbols. 
        pValue  - p-value for accepting the POMM using Pc. 
        nSample - number of samples for calculating pValue. 
        ngramStart - starting ngram, 1, MARKOV, 2, second oreder Markov, etc.
        Pcut - ignore transition probabilities below this value
        stateMergeMethod - how step (3) searches for same-symbol state groups to collapse.
                                        'dendrogram' (default) descends the linkage tree from the root, testing the
                                        collapse of each subtree into one state. A subtree that passes is accepted and
                                        not subdivided; one that fails is replaced by its two children. Acceptance is
                                        per branch, so a well-separated group of states still collapses when a sibling
                                        group cannot, and there is no distance threshold to tune. stateMergeParam is
                                        unused in this mode.
                                        'threshold' is the legacy sweep controlled by stateMergeParam.
        stateMergeParam - [maxV, minV, step], state merging parameter, max, min, and step stize.
                                        Used only when stateMergeMethod='threshold'.
                                        Values tested from maxV to minV decreasing with stepSize. Stops for the fist pv > pValue.
                                        The parameter ranges from 1 to 0. As it decreases, the model becomes more complex.
                                        Adjust maxV, minV, step for your sequences.

        mergeSteps - high-to-low thresholds before pValue. S9 (default) uses (0.9, 0.5, 0.2);
                     non-priority searches also use 0.05. () merges at pValue only.
                     Steps above the starting model's p-value are skipped.
        refitAfterMerge - by default refit each merge with Baum-Welch. False uses pooled
                          visit-weighted transitions instead. The legacy enumeration sampler
                          and pairSelectionSize select pooled merges unless refit is specified.
        pairHistory - 'auto' (default) selects 'priority' for exact refits and None otherwise.
                      'priority' filters pairs using the latest scores at each mergeSteps
                      threshold, then ranks pairs globally at the final threshold. Each
                      candidate must still pass on the current model. 'filter' keeps stepped
                      filtering through the final threshold, 'reject' only retires strongly
                      rejected pairs. None disables history. History requires exact refits.
        pairSelectionSize - None tests all pooled pairs. A positive integer ranks them by forward
                            likelihood and chooses the highest p in the first passing block of that
                            size. Independent of the hardware dispatch limit. Requires no refit.
        nullSampler - 'exact' (default) or 'enumeration', the biased sampler used until 2026-12-29.
        ngramPValue - merging starts from the shortest n-gram model with p at or above this (default ngramPValueDefault = 0.5).
                      At most ngramExtra longer n-grams are tried after the first acceptable one; if none reaches it, the one 
                      with the highest p is used. 0 starts from the first acceptable one.

        Return: 
        
        S - the final state
        P - the final transition prob
        pv - p-value of the observed seqeunce
        PBs - PBs sampled from the final model
        PbT - Pb of the observed sequences on the final model

    MinPOMMSimpDeleteStates(S,osIn, nRerun=50, pValue=pValue, nSample=10000, fnSave='')
        
         Simplify by deleting states and making sure that the maximum likelihood remains within bound. 
         Input parameters:
            S - initial POMM
            osIn - observed sequences
            nRerun - number of times B-W is run with different seeds. 
         Return res
            res = None if no update of S
            otherwise
                S, P, pv, PBs, PbT, Pc = res               

            S - state vector
            P - transition probabilities
            Pc - sequence completeness
            pv - pvalue
    
        
        
   Some other usefyl functions     

       getPVSampledSeqsPOMM(S, P, osIn,nSample = 10000)

           get the p-value of the observed seqeunces against the Pb of the sampled sequences for a given POMM
           This method is through generating sequences from POMM
           Inputs:
               S, state vector
               P, transition probabilities
                osIn, observed sequence
                nSample, number of samples, default 10000
            Returns:
                pv, p-value of the observed sequence on the model.
                PBs, modified sequence completeness sampled
                PbT, modified sequence completeness of the observed sequences
     
     
        getUniqueSequences(osIn)

            Input:
                osIn, list of sequences
            Returns:
                osU, unique sequences
                osK, number of times the unique sequences appear
                symU, symbols.
     
     
        BWPOMMCParallel(S,osInO,maxSteps=5000,pTol=1e-6, nRerun=50)

            Parallel version of BWPOMM, calling C function BWPOMMC from libPOMM.h   
            Inputs:
                S, state vector
                osInO, observed sequences
                maxSteps, maximum number of steps for updating the transition probabilities
                pTol, tolerance for the transition probabilities
                nRerun, number of times the algorithm is run. 
            Returns:
                P, computed transition matrix
                MLmax, maximum log likelihood
                Pc, sequence completeness of the input sequences on the model
                stdML, standard deviation of the maximum likelihood achieved for all runs. 
                MK, list of maximum likelihoods
     
     
        getUniuqeSequencesProbConfidenceIntervals(osK, alpha)

            get the confidence intervals of the probabilities of unique sequences
            Input
                osK - counts of the occurances of unique sequences
                alpha - significance level
            Output
                pL - array, lower bounds of the confidence intervals
                pU - array, upper bounds of the confidence intervals. 
     
     
        computeLogLike(S, P,osU,osK)

            Compute log likelihood of the seqeucens given the POMM. 
            inputs
                S, states
                P, transition matrix
                osU, unique sequences
                osK, counts. 
            returns
                llk, log likelihood.
     
     
        normP(P, Pcut=0.0)

            normalize the transition matrix. Enforce the fact that the first row is the start state, and the second row is the end state. 
            return P
          
        generateSequencePOMM(S,P,nseq)

            given the state transition matrix, generate the observed seqeunces.
            Assumptionm, S[0], S[1] are the start and the end states. 
            Inputs:
                S, state vector
                P, transition probability
                nseq, number of sequences to be generated
            Output:
                gs, generated sequences
     

        printP(P)

            print the transition matrix in a nice form.
     
        
        getSequenceProbModel(S,P,osIn,osU = [])

            Given the model, compute the probabilities of unique sequences in osIn. 
            Input parameters:
                S, states
                P, transition probabilities
                osIn, observed sequences.
                osU, unique sequences in osIn. If empty, computed. 
            Returns osU, PU
                osU, unique sequences
                PU, probabilities of unique sequences.  
     
        computeSequenceCompleteness(S,P,osIn,osU = [])

            compute the sum of the probabilities of all unique sequences given the state machine.   
            Inputs
                S, states
                P, transition probabilities
                osIn, observed sequences.
                osU, unique sequences in osIn. If empty, computed. 
            Outputs
                Pc, sequence completeness
                Ps, probabilities of the sequences
     
     
        computeSequenceProb(ss, S, P)

            compute the probability of the sequence given the model
            Inputs: 
                ss, sequence
                S, state vector
                P, transition matrix
            Returns
                ps, probability of the sequence. 
     
     
        stateSeq, prob = SeqcomputeMostProbableStateSequence(S,P,seq)
     
            compute the most likely path of the state given the sequence
            Input:
                S - state vector
                P - transition probabilities
                seq - sequence
            Return:
                stateSeq - the most probable state sequence
                prob - probability of the most probable sequence
     
     
        SampleTransitionCounts(P,N)

            This function returns the number of transition sampled with transition probability P.
            The total number of sampling is N.  
            Inputs: 
                P, 1d array, transition probabilities
                N, number of transitions sampled.
            Returns"
                C, 1d array, number of times each choice is selected. 
     
     
        ConstructMarkovModel(osIn,syms,pcut = 0.0)

            This function constructs Markov model 
            Inputs:
                osIn, List of input sequences
                syms, symbols in the seuqencs       
            return 
                P, transition matrix 
                S, state vector
                C, counts of transitions
     
        CreateMarkovModelFanout(nSyms,nFanOut)

            create a Markov model with nSyms, with the fan out from each state maxed to nFanout. 
            the transition probabilities are equal for each transition. 
            Inputs
                nSyms - number of symbols
                nFanOut - maximum number of fan out. the number of fan out can be small if some unreachable states are deleted.
            returns 
                S, state vector 
                P, transition matrix
     
        CreatePOMMFanout(nSyms,nExtra,nFanOut)

            create a POMM with nSyms, with the fan out from each state maxed to nFanout. 
            the transition probabilities are equal for each transition. 
            Inpits:
                nSyms - number of symbols
                nExtra - number of extra states for each symbol
                nFanOut - maximum number of fan out. the number of fan out can be small if some unreachable states are deleted.
            Returns: 
                S, state vector 
                P, transition matrix
     
        
        removeUnreachableStates(S,P)

            remove states that are unreachiable from the start state. Keep the transitions to the end states.   
            Inputs:
                S, P
            Returns:
                S, P
     
     
        deleteTransitionSmallProb(S,P,Pcut = 0.01)

            detete connections with small transition probabilities.     
            Inputs:
                S, state vector
                P, transition matrix
                Pcut, transition probability threshold for cutting. 
     
     
        convertToNumericalSequences(seqsIn,symsIn)

            convert sequences into numerical sequences with syms from 1 - n, where n is the number of symbols.
            Inputs:
                seqsIn, input sequences, array of arrays
                symsIn, symbols in the input sequences, array
            returns:
                seqs, numerical sequences
                syms,numerical syms corresponding to symsIn, basically the numerical order of a symbol in symsIn
     
     
        getNumericalSequencesNonRepeat(seqs,syllableLabels)

            Get non-repeat sequences in numberical form read for analysis from strings. 
            Inputs
                seqs, sequences
                syllableLabels, labels of syllables in the sequences
            returns 
                osIn, numerical sequences generated
                repeatNumSeqs, repeat numbers of each syllable in the sequence. 
                Syms, dictionary converging syms to numerics
                Syms2, dictionary converging numerics to syms  
     
        getNumericalSequencesNonRepeatCreateSyllableLabels(seqs)
            get numerical sequences with no repeats from symbol sequences seqs
            if a symbol 'A' is repeated n times, a new symbol is created 'A_n'
            Inputs:
                seqs - symbol sequences
            Returns
                numericSeqs         - numerical sequence, contains no repeats
                syllableLabels      - syllable labels, symbols such as 'A_3' denotes AAA.
                Syms                - dictionary for converting symbols to numerics
                Syms2               - dictionary for converting numerics to symbols.
     
        plotTransitionDiagram(S,P,Pcut=0.01,filenameDot='temp.dot',filenamePDF='temp.pdf',removeUnreachable=False,markedStates=[],labelStates=0)

            plot the transition matrix diagram using Graphviz. 
            Inputs:
                S, symbols associated with the states. 
                P, transition matrix. 
                Pcut, do not plot if the transition probability is below Pcut. 
                filenameDot, filenamePDF, filenames for storing the dot file and the PDF file. 
     
     
        plotTwoPOMMsStateCorrespondences(S1,P1,Syms21,S2,P2,Syms22,StateCorres21,filenameDot)

            plot two POMM models in a way such that the corresponding states occupy the same positions. 
            parameteres:
                S1, P1, Syms21 - POMM 1, state vector, transition probabilities, Syms2
                S2, P2, Syms22 - POMM 2
                StateCorres21 - disctionary of state correspondence from POMM 2 to POMM 1. 
                filenameDot - filename of the dot file created. 
     
        plotSequenceCompleteness(PCs,ylimMax=-1,xlimlow=0, width=0.02, ticks = [0,0.5,1])

            plot sequence completeness in a nice way. 
     
     
        randomSelectInd(nind, ntot, excludeInd = -1)

            randomly select nind out of ntot
            excludeInd != -1, exclude this index. 
            
     
        MergeStates(S,P,mergeInds)

            merge states, keep the state vector structure but change the transition probability matrix
            merge state ii to jj. The list is given in mergeInds
            NOTE: merge is order dependent! Do not merge into empty state (1,2), (3,1) would be wrong because 1 is empty after (1,2). 
            keep the connections, recalcuate the transition proabilities. 
            returns updated transition probabilties. 
     
        getStepProbability(osT,nSym,nSteps)

            get the step probability distribution.      
            Inputs:
                osT, sequences, symbols are numerical 1 to nSym
                nSym, number of sylmols 
                nStep, number of steps for computing the probabilities. 
             Return
                PSteps, nStep x (nSym+1) matrix. PSteps[:,0] is the probability of ending at the steps. 
     
     
        generateSequenceSamples(S,P,N,nSample=nSample)

            generegate nSample sets of N sequences from the POMM. 
            Inputs:
                S - state vector
                P - transition matrix
                N - number of sequences in each set.
                nSample - number of sets sampled. 
            Return:
                osSampled - sampled sets of sequences
     
        computePsStatsInSamples(osTSamples,ss,Ps0)  

            compute the Ps of subsequence ss in the sampled seqeunces, return confidence intervals. 
            Inputs:
                osTSamples - sampled sequences
                ss - subsequence
                Ps0 - Ps of the subsequence in the observed set
            Returns:
                pv - p-value of the observed Ps0 being larger than the smapled. 
                pL - lower bound of Ps in 95% confidence interval
                pS - upper bound of Ps in 95% confidence interval   
                pMedian - median value of the distribution
     
     
        computeNumTasksProc(nTot)

            blance load on multiple process, returns arrar of number of computations each process should handle. 
            usefule wen nStask is not multiples of nProc
            Inputs:
                nTot - total number of tasks
            returns
                NS - list of length nProc, number of tasks assinged to each processor
     
        RemoveRareSequences(osIn, pCut = 0.001)

            remove unique sequences with probability smaller than pCut. 
            Inputs:
                osIn - list of sequences
                pCut - sequences with probability smaller that pCut are deleted
            Retuts:
                osOut - list of sequences returned. 
     
        getSequenceCompletenessSampleToSample(osRef, osIn)  

            Compute sequence completeness comparing samples
            Inputs:
                osRef - reference sequences
                osIn  - sequences to be compared
            Returns:
                Pc - sequence completeness
     
        plotSequenceLengthDistribution(seqs,fn='')

            Plot sequence length distribution and save to fn.           
     
        plotProbDistribution(Ps,ylimMax=-1,xlimlow=0, width=0.02, xticks = [0,0.2,0.4,0.6,0.8,1],yticks = [])   

            plot sequence completeness in a nice way. 
     
        AIC = computeAIC(S,P,osU,osK) 

            compute AIC score given the model. 
            parameters:
            S - state vectorr
            P - transition probabilities
            osIn - observed sequences
            return:
            AIC


        S, P, SnumVis = constructNGramPOMM(osIn, ng);

            Constructs ngram POMM model from the sequences osIn.
            Inputs:

                osIn    - observed sesequences
                ng      - length of order of the ngram Markov model. ng=1 is the Markov model, ng=2 is the 2nd order Markov model, etc
            
            Returns:
            
                S       - State vector
                P       - Transition probabilities
                SnumVis - number of times a state visited. 

"""

###
# Module-level intermediate-data I/O.
# Shared by NGramPOMMSearch and MinPOMMSimpDeleteStates -- keep ONE copy
# at module level; do not re-nest these inside the search function.
###

# Thresholds at which states are merged before the final one, pValue. Merges that
# hardly change the model are then made first, whatever the order of the symbols.
mergeStepsDefault = (0.9, 0.5, 0.2)  # S9: the final step uses the priority queue.
_fullMergeSteps = (*mergeStepsDefault, 0.05)  # Non-priority searches.
ngramPValueDefault = 0.5            # Merging starts from the shortest n-gram model with p at or above this. A higher value, or
                                    # starting from the first accepted model, ended with more states in tests.
ngramExtra = 3                      # n-gram orders tried after the first accepted one, if its p is below ngramPValueDefault.


DEFAULT_STAGE4_MAX_STEPS = 500
# Batch size affects merge order; the pool size only affects scheduling.
REFIT_BATCH_SIZE = 8


def _linuxRefitLimit(available, root=Path('/sys/fs/cgroup'), membership=Path('/proc/self/cgroup')):
    """Cap the pool by visible cgroup v2 CPU quotas, including parent limits."""
    paths = [root]
    try:
        for line in membership.read_text().splitlines():
            if line.startswith('0::'):
                relative = Path(line[3:].lstrip('/'))
                if '..' not in relative.parts:
                    paths.extend(root / p for p in (relative, *relative.parents) if p.parts)
                break
    except OSError:
        pass
    for group in paths:
        try:
            quota, period = (group / 'cpu.max').read_text().split()
            if quota != 'max' and int(period) > 0:
                available = min(available, max(1, int(quota) // int(period)))
        except (OSError, ValueError):
            continue
    return available


def _detectRefitWorkers():
    """One CPU worker per available physical core; avoid counting SMT siblings twice."""
    available = nCPU
    try:
        if sys.platform == 'darwin':
            physical = int(subprocess.check_output(
                ['/usr/sbin/sysctl', '-n', 'hw.physicalcpu'],
                stderr=subprocess.DEVNULL, timeout=2))
            if physical > 0:
                return min(physical, available)
        elif sys.platform.startswith('linux'):
            allowed = os.sched_getaffinity(0)
            available = _linuxRefitLimit(min(available, len(allowed)))
            # The same sibling list identifies a core even when affinity
            # permits just one of its hardware threads.
            topology = Path('/sys/devices/system/cpu')
            cores = {(topology / f'cpu{i}/topology/thread_siblings_list').read_text().strip()
                     for i in allowed}
            if cores and '' not in cores:
                return max(1, min(len(cores), available))
    except (AttributeError, OSError, ValueError, subprocess.SubprocessError):
        pass
    # Keep the old conservative policy when topology is unavailable.
    return max(1, min(8, nProc, available))


DEFAULT_REFIT_WORKERS = _detectRefitWorkers()


def _resolveFirstPass(stage4Schedule, stage4FirstPass):
    """Only G1c opts into G5a automatically. None keeps the full budget."""
    if stage4FirstPass == "auto":
        return DEFAULT_STAGE4_FIRST_PASS if stage4Schedule == "G1c" else None
    if stage4FirstPass is not None and (stage4FirstPass not in STAGE4_FIRST_PASS_CAPS
                                        or stage4Schedule != "G1c"):
        raise ValueError(f"stage4FirstPass requires one of {tuple(STAGE4_FIRST_PASS_CAPS)} "
                         "with G1c sampling")
    return stage4FirstPass


_CHECKPOINT_INTERVAL_S = 10 * 60


def saveIntermediateData(ngStart, ngFinal, S, P, SnumVis, pv, PBs, PbT,
                         sm_markov, sm_merged, sm_deleted, fnSaveIntermediate,
                         pairwise_complete=False, pairwise_pvs=None,
                         mergeStep=None, nullSampler=None, pairHistory=None,
                         stage4MaxSteps=DEFAULT_STAGE4_MAX_STEPS,
                         stage4Schedule=None, stage4FirstPass="auto"):
    print(f'    Saving intermediate data to {fnSaveIntermediate}')
    nullSampler = _resolveNullSampler(nullSampler)
    if stage4Schedule is None:
        stage4Schedule = DEFAULT_STAGE4_SCHEDULE if nullSampler == "exact" else "baseline"
    res = {
        'ngStart': ngStart,
        'ngFinal': ngFinal,
        'S': S,
        'P': P.toarray() if sparse.issparse(P) else P,
        'SnumVis': SnumVis,
        'pv': pv,
        'PBs': PBs,
        'PbT': PbT,
        'sm_markov': sm_markov,
        'sm_merged': sm_merged,
        'sm_deleted': sm_deleted,
        'pairwise_complete': pairwise_complete,
        'pairwise_pvs': pairwise_pvs,
        'pairHistory': pairHistory,
        'stage4MaxSteps': stage4MaxSteps,
        'stage4Schedule': stage4Schedule,
        'stage4FirstPass': _resolveFirstPass(stage4Schedule, stage4FirstPass),
        'mergeStep': mergeStep,
        'nullSampler': nullSampler,
    }
    # Same-directory replacement also works on shared storage: readers see
    # either the last complete checkpoint or the new one, never a partial pickle.
    target = Path(fnSaveIntermediate)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=f'.{target.name}.',
                                         delete=False) as f:
            tmp = Path(f.name)
            pickle.dump(res, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
    except BaseException:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
        raise


def readIntermediateData(fnSaveIntermediate):
    print(f'    Reading intermediate data from {fnSaveIntermediate}')
    with open(fnSaveIntermediate, 'rb') as f:
        res = pickle.load(f)
    return (
        res['ngStart'],
        res['ngFinal'],
        res['S'],
        res['P'],
        res['SnumVis'],
        res['pv'],
        res['PBs'],
        res['PbT'],
        res['sm_markov'],
        res['sm_merged'],
        res.get('sm_deleted', []),   # tolerate pre-sm_deleted intermediate files
        res.get('pairwise_complete', False),
        res.get('pairwise_pvs', None),   # tolerate files without the pv cache
    )


def _readMergeStep(fnSaveIntermediate):
    """Merging threshold of a checkpoint; None in files without steps."""
    with open(fnSaveIntermediate, 'rb') as f:
        return pickle.load(f).get('mergeStep')


def _checkCheckpointSampler(fnSaveIntermediate, sampler, stage4MaxSteps=DEFAULT_STAGE4_MAX_STEPS,
                            stage4Schedule=None,
                            stage4FirstPass="auto"):
    """Refuse to continue a search whose merges were tested differently."""
    with open(fnSaveIntermediate, 'rb') as f:
        settings = pickle.load(f)
    saved = settings.get('nullSampler', 'enumeration')
    if settings.get('rankMaxSteps') is not None:
        raise ValueError("Checkpoint rankMaxSteps differs; use a separate save path.")
    if saved != sampler:
        raise ValueError(
            f"{fnSaveIntermediate} was made with nullSampler='{saved}', not "
            f"'{sampler}'. Delete it to start over, or pass nullSampler="
            f"'{saved}' to continue it.")
    if stage4Schedule is None:
        stage4Schedule = DEFAULT_STAGE4_SCHEDULE if sampler == "exact" else "baseline"
    saved_schedule = settings.get('stage4Schedule', 'baseline')
    if saved_schedule != stage4Schedule:
        raise ValueError(f"Checkpoint uses stage4Schedule={saved_schedule!r}, not "
                         f"{stage4Schedule!r}. Use the saved schedule or a new save path.")
    saved_pass = settings.get('stage4FirstPass')
    if saved_pass != _resolveFirstPass(stage4Schedule, stage4FirstPass):
        raise ValueError(f"Checkpoint uses stage4FirstPass={saved_pass!r}. "
                         "Use the saved first-pass setting or a new save path.")
    # Checkpoints predating the Stage 4 option used the original 10,000 limit.
    saved_limit = settings.get('stage4MaxSteps', 10000)
    if saved_limit != stage4MaxSteps:
        raise ValueError(f"Checkpoint uses stage4MaxSteps={saved_limit}, not "
                         f"{stage4MaxSteps}. Use a new save path for a different limit.")


def _modelFingerprint(S, P, tag=''):
    """Identify a model by content, so a cache outlives the process.

    Step (4) scores a pair against a specific frozen model; the resulting pv
    is meaningless for any other. modelVersion cannot serve here because it is
    an in-process counter that restarts at 0, so the model is hashed instead.
    P comes back from the pickle bit-identical, so the digest is stable.
    ``tag`` separates p-values measured with and without the merge refit.
    """
    digest = hashlib.blake2b(digest_size=16)
    digest.update(tag.encode())
    digest.update(repr(list(S)).encode())
    if sparse.issparse(P):
        P = P.toarray()  # Checkpoints keep the original dense wire format.
    digest.update(np.ascontiguousarray(P, dtype=np.float64).tobytes())
    return digest.hexdigest()


def _loadPairwisePvCache(saved, S, P, tag=''):
    """Return the saved pair p-values if they belong to this exact model."""
    if not saved:
        return {}
    if saved.get('model') != _modelFingerprint(S, P, tag):
        print('    Saved pairwise p-values are for an older model; discarding.')
        return {}
    cached = {
        (int(ii), int(jj)): float(pv)
        for (ii, jj), pv in saved.get('pvs', {}).items()
    }
    if cached:
        print(f'    Reusing {len(cached)} pair p-values from the checkpoint.')
    return cached


def _recordPairwisePvs(results, scored):
    """Add a batch of measured pair p-values to the per-model cache."""
    for result in results:
        scored[(int(result['ii']), int(result['jj']))] = float(result['pv'])


def _emptyPairwisePvCache():
    """A cache that matches no model, so the first symbol seeds it."""
    return {'model': None, 'pvs': {}}


def _mergeStateJJtoII(ii, jj, N, SnumVisTestIn, PTestIn, quiet=False):
    """Apply the raw visit-weighted transformation merging state jj into ii."""
    if not quiet:
        print(f'    merging states {ii}, {jj}')

    SnumVisTest = SnumVisTestIn.copy()
    Pold = PTestIn
    PTest = PTestIn.copy()

    wi = SnumVisTest[ii]
    wj = SnumVisTest[jj]
    w = wi + wj

    if w > 0:
        ai = wi / w
        aj = wj / w
    else:
        ai = 0.5
        aj = 0.5

    selfLoop = (
        ai * (Pold[ii, ii] + Pold[ii, jj])
        + aj * (Pold[jj, ii] + Pold[jj, jj])
    )
    PTest[ii, :] = ai * Pold[ii, :] + aj * Pold[jj, :]
    others = np.ones(N, dtype=bool)
    others[[ii, jj]] = False
    PTest[others, ii] = Pold[others, ii] + Pold[others, jj]
    PTest[ii, ii] = selfLoop
    PTest[jj, :] = 0.0
    PTest[:, jj] = 0.0
    PTest[jj, 1] = 1.0

    SnumVisTest[ii] = wi + wj
    SnumVisTest[jj] = 0
    return SnumVisTest, PTest


def _mergeStateGroup(cluster, N, SnumVisIn, PIn):
    """Fold every state in ``cluster`` into its first member.

    Applies the raw, visit-weighted transformation of ``_mergeStateJJtoII``
    once per trailing member. The result is left unnormalized so that a
    caller accumulating several groups reproduces the semantics of merging
    them all and calling ``normP`` once at the end.
    """
    SnumVisOut = SnumVisIn.copy()
    POut = PIn.copy()
    ii = int(cluster[0])
    for jj in cluster[1:]:
        SnumVisOut, POut = _mergeStateJJtoII(ii, int(jj), N, SnumVisOut, POut)
    return SnumVisOut, POut


def _packSequencesBW(osU, osK):
    """Flatten the unique sequences into the integer arrays the C code reads."""
    flat = []
    for ss in osU:
        flat.append(0)
        flat.extend(int(x) for x in ss)
        flat.append(-1)
    return (np.asarray(flat, dtype=np.int32),
            np.ascontiguousarray(osK, dtype=np.int32))


def _fitMergedTransitions(S, P, packedSeqs, pTol=1e-6, maxSteps=10000):
    """Baum-Welch refit of a merged P. Returns P, keep, ml, nUnreachable.

    keep lists the states the fit used; it is None if no fit was possible.
    """
    PFull = normP(np.array(P, dtype=np.float64))
    keep = np.flatnonzero(_reachableStates(PFull))
    if 1 not in keep:
        return PFull, None, -np.inf, len(packedSeqs[1])

    Ssub = np.ascontiguousarray(np.asarray(S)[keep], dtype=np.int32)
    Psub = np.ascontiguousarray(PFull.take(keep, axis=0).take(keep, axis=1))
    seqs, counts = packedSeqs
    intp = ctypes.POINTER(ctypes.c_int)
    nUnreachable = ctypes.c_int(0)
    nIterations = ctypes.c_int(0)
    ml = lib.BWPOMMCSparse(
        ctypes.c_int(len(seqs)), seqs.ctypes.data_as(intp),
        ctypes.c_int(len(counts)), counts.ctypes.data_as(intp),
        ctypes.c_int(len(keep)), Ssub.ctypes.data_as(intp),
        Psub.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_double(pTol), ctypes.c_int(int(maxSteps)),
        ctypes.byref(nUnreachable), ctypes.byref(nIterations),
    )
    if nUnreachable.value < 0 or not np.isfinite(Psub).all():
        raise RuntimeError("Baum-Welch refit of a merged model failed")

    # The fit creates no connection, so only existing ones can have changed.
    rows, cols = np.nonzero(Psub)
    kept = np.zeros(len(PFull), dtype=bool)
    kept[keep] = True
    old = np.flatnonzero(PFull)
    n = PFull.shape[1]
    old = old[kept[old // n] & kept[old % n]]
    PFull.flat[old] = 0.0
    PFull[keep[rows], keep[cols]] = Psub[rows, cols]
    return PFull, keep, float(ml), int(nUnreachable.value)


def _fitMergedPair(ii, jj, symbols, model, SnumVis, packedSeqs, pTol=1e-6,
                   maxSteps=10000, *, plannedGroup=False, groupStats=None):
    """_mergeStateJJtoII followed by _fitMergedTransitions, on connections only.

    ``model`` is P as a CSR matrix with sorted indices. Returns the flat indices
    and values of the nonzero transitions, keep, ml and nUnreachable; or None if
    the end state cannot be reached.
    """
    N = len(symbols)
    w = SnumVis[ii] + SnumVis[jj]
    ai, aj = (SnumVis[ii] / w, SnumVis[jj] / w) if w > 0 else (0.5, 0.5)
    rowPtr = np.ascontiguousarray(model.indptr, dtype=np.int32)
    colInd = np.ascontiguousarray(model.indices, dtype=np.int32)
    size = int(model.nnz) + N + 1
    source = np.empty(size, dtype=np.int32)
    target = np.empty(size, dtype=np.int32)
    value = np.empty(size, dtype=np.float64)
    reachable = np.zeros(N, dtype=np.uint8)
    seqs, counts = packedSeqs
    intp = ctypes.POINTER(ctypes.c_int)
    doublep = ctypes.POINTER(ctypes.c_double)
    nFitted, nUnreachable, nIterations = (ctypes.c_int(0) for _ in range(3))
    ml = ctypes.c_double(0.0)
    if plannedGroup and (ii, jj) != (-1, -1):
        raise ValueError("H1 requires an already collapsed group")
    if plannedGroup:
        planned = ctypes.c_int()
    kernel = lib.BWPOMMCPlannedGroup if plannedGroup else lib.BWPOMMCMergedPair
    n = kernel(
        len(seqs), seqs.ctypes.data_as(intp),
        len(counts), counts.ctypes.data_as(intp),
        N, symbols.ctypes.data_as(intp), rowPtr.ctypes.data_as(intp),
        colInd.ctypes.data_as(intp), model.data.ctypes.data_as(doublep),
        *(() if plannedGroup else (ii, jj, float(ai), float(aj))), pTol, int(maxSteps),
        source.ctypes.data_as(intp), target.ctypes.data_as(intp),
        value.ctypes.data_as(doublep),
        reachable.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)),
        ctypes.byref(nFitted), ctypes.byref(ml),
        ctypes.byref(nUnreachable), ctypes.byref(nIterations),
        *((ctypes.byref(planned),) if plannedGroup else ())
    )
    if groupStats is not None:
        groupStats(nIterations.value, maxSteps, plannedGroup and bool(planned.value), n < 0)
    if n == -2:
        return None
    if n < 0 or not np.isfinite(value[:n]).all():
        raise RuntimeError("Baum-Welch refit of a merged model failed")
    index = source[:n].astype(np.int64) * N + target[:n]
    nonzero = value[:n] != 0
    index, value = index[nonzero], value[:n][nonzero]
    order = np.argsort(index, kind='stable')
    return (index[order], value[order], np.flatnonzero(reachable),
            float(ml.value), int(nUnreachable.value))


def _expectedVisits(P, keep, SnumVis, packedSeqs):
    """Expected number of visits to each state used in the fit.

    v = start + v P, with the end state absorbing. Other states keep SnumVis.
    """
    if keep is None:
        return list(SnumVis)
    rows, cols = np.nonzero(P)
    return _expectedVisitsFromEdges(rows, cols, P[rows, cols], keep, SnumVis, packedSeqs)


def _expectedVisitsFromEdges(rows, cols, values, keep, SnumVis, packedSeqs):
    """Solve on the raw fit, before clipping or dropping orphaned states."""
    keep = np.asarray(keep, dtype=np.int64)
    n = len(keep)
    position = np.full(len(SnumVis), -1)
    position[keep] = np.arange(n)
    used = (position[rows] >= 0) & (position[cols] >= 0) & (rows != 1)
    rows, cols = rows[used], cols[used]
    # I - A transposed, with A the connections between the states in keep.
    system = sparse.identity(n, format='csc') - sparse.csc_matrix(
        (values[used], (position[cols], position[rows])), shape=(n, n))
    e = np.zeros(n)
    e[position[0]] = 1.0
    try:
        visits = splu(system).solve(e) * float(np.sum(packedSeqs[1]))
    except RuntimeError as exc:
        raise np.linalg.LinAlgError(str(exc)) from exc
    SnumVisOut = list(SnumVis)
    for pos, k in enumerate(keep):
        if k > 1:
            SnumVisOut[k] = float(visits[pos])
    return SnumVisOut


def _refitMergedModel(S, P, SnumVis, packedSeqs, pTol=1e-6, maxSteps=10000):
    """Refit the transition probabilities of a merged model with Baum-Welch.

    One EM run starts from the merged P, so the connections are kept (EM never
    creates one) and the result is deterministic. States orphaned by the merge
    are left out of the fit but keep their place in S and P, so the caller's
    state indices stay valid. The visit counts, which weight later merges,
    become the visits expected under the refitted model.

    Returns SnumVis, P, ml, nUnreachable. ml only counts the sequences the
    model can produce; nUnreachable is the number of unique ones it cannot.
    """
    PFit, keep, ml, nUnreachable = _fitMergedTransitions(
        S, P, packedSeqs, pTol=pTol, maxSteps=maxSteps
    )
    return _expectedVisits(PFit, keep, SnumVis, packedSeqs), PFit, ml, nUnreachable


class _RefittedPair(dict):
    """One merged and refitted pair, keeping only its nonzero transitions.

    A symbol with many states has thousands of pairs, too many to hold a full
    matrix for each. 'P' and 'SnumVis' are made when asked for, and not kept.
    """

    def connections(self):
        """Sources, targets and probabilities of 'P', normalized as in normP."""
        N, Pcut = self['N'], self['Pcut']
        source, target = np.divmod(self['index'], N)
        value = self['value']
        ends = source == 1                      # the end state is left alone
        used = ends | ((target != 0) & ~((source == 0) & (target == 1)))
        for _ in range(2):                      # as normP does
            used &= ends | (value >= Pcut)
            source, target, value, ends = (
                x[used] for x in (source, target, value, ends))
            total = np.bincount(source, weights=value, minlength=N)
            total[1] = 1.0
            value = value / total[source]
            used = value != 0
        return source[used], target[used], value[used]

    def sparseVisits(self):
        visits = list(self['SnumVisFrozen'])
        visits[self['ii']] += visits[self['jj']]
        visits[self['jj']] = 0
        if self['keep'] is None:
            return visits
        rows, cols = np.divmod(self['index'], self['N'])
        return _expectedVisitsFromEdges(rows, cols, self['value'], self['keep'],
                                        visits, self['packedSeqs'])

    def __missing__(self, key):
        if key not in ('P', 'rawP', 'SnumVis'):
            raise KeyError(key)
        N = self['N']
        P = np.zeros((N, N))
        if key == 'P':
            source, target, value = self.connections()
            P[source, target] = value
            return P
        P.flat[self['index']] = self['value']
        if key == 'rawP':
            return P
        if 'visits' in self:                    # a merged group
            visits = self['visits']
        else:
            visits = list(self['SnumVisFrozen'])
            visits[self['ii']] = visits[self['ii']] + visits[self['jj']]
            visits[self['jj']] = 0
        return _expectedVisits(P, self['keep'], visits, self['packedSeqs'])


def _refitMergedGroup(cluster, symbols, model, SnumVis, packedSeqs, Pcut,
                      pTol=1e-6, maxSteps=10000, *, plannedGroup=False, groupStats=None):
    """_mergeStateGroup followed by a refit, on connections only.

    ``model`` is P as a CSR matrix with sorted indices. Returns None if the end
    state cannot be reached after the merge.
    """
    N = len(symbols)
    ii = int(cluster[0])
    visits = list(SnumVis)
    share = {ii: 1.0}                   # weight of the row of each member
    for jj in cluster[1:]:
        jj = int(jj)
        print(f'    merging states {ii}, {jj}')
        w = visits[ii] + visits[jj]
        ai, aj = (visits[ii] / w, visits[jj] / w) if w > 0 else (0.5, 0.5)
        share = {state: x * ai for state, x in share.items()}
        share[jj] = aj
        visits[ii], visits[jj] = w, 0
    weight = np.ones(N)
    weight[list(share)] = list(share.values())
    merged = np.arange(N)
    merged[list(share)] = ii
    orphans = [state for state in share if state != ii]
    source = np.repeat(np.arange(N), np.diff(model.indptr))
    both = sparse.coo_matrix(
        (np.concatenate([model.data * weight[source], np.ones(len(orphans))]),
         (np.concatenate([merged[source], orphans]).astype(np.int64),
          np.concatenate([merged[model.indices],
                          np.ones(len(orphans), dtype=np.int64)]))),
        shape=(N, N)).tocsr()
    both.sort_indices()
    # With ii = jj = -1 no further states are merged.
    fitted = _fitMergedPair(-1, -1, symbols, both, visits, packedSeqs,
                            pTol=pTol, maxSteps=maxSteps, plannedGroup=plannedGroup,
                            groupStats=groupStats)
    if fitted is None:
        return None
    index, value, keep, ml, nUnreachable = fitted
    return _RefittedPair(
        ii=ii, jj=ii, ml=ml, nUnreachable=nUnreachable, refitted=True, N=N,
        Pcut=Pcut, keep=keep, index=index, value=value, visits=visits,
        packedSeqs=packedSeqs,
    )


# Pairwise merging, with refits. After a symbol's first merge the search goes on
# down the same ranking until this many further pairs in a row are rejected.
# 0 gives one merge per symbol and sweep.
_PAIR_MISSES = 24
# Leave out symbols without an acceptable pair until a sweep merges nothing.
_PAIR_REST = True


class _PairHistory:
    """Per-search hints keyed by stable IDs, not mutable transition matrix indices."""

    def __init__(self, size, mode, target):
        self.ids = list(range(size))
        self.next_id = size
        self.mode = mode
        self.cutoff = max(0., target - 0.005)
        self.scores = {}

    def advance(self, retained, groups):
        # A collapse creates a new state, never inheriting a parent's veto.
        # The other indices may also shift as unreachable states disappear.
        for group in groups:
            self.ids[group[0]] = self.next_id
            self.next_id += 1
        self.ids = [self.ids[k] for k in retained]

    def key(self, i, j):
        a, b = self.ids[i], self.ids[j]
        return (a, b) if a < b else (b, a)

    def record(self, result, error=earlyDecisionError):
        """Replace the pair's previous priority and bound, even if its p fell."""
        n = len(result['PBs'])
        p = float(result['pv'])
        upper = _earlyBounds(round(n * p), n, error)[1]
        self.scores[self.key(result['ii'], result['jj'])] = (p, upper)

    def eligible(self, i, j, threshold):
        score = self.scores.get(self.key(i, j))
        if score is None:
            return True
        upper = score[1]
        return upper >= self.cutoff and (self.mode == 'reject' or upper >= threshold)

    def pairs(self, S, sm, threshold):
        iid = np.flatnonzero(np.asarray(S) == sm).tolist()
        return [(a, b) for pos, a in enumerate(iid) for b in iid[pos+1:]
                if self.eligible(a, b, threshold)]

    def queue(self, S, symbols, threshold):
        """Rank surviving pairs by their latest measurement across passes.

        Called after the last filtered threshold and again after each queue
        merge. Deferred pairs retain their last estimate; new ones go first.
        """
        ranked = []
        for sm in symbols:
            for i, j in self.pairs(S, sm, threshold):
                p, _ = self.scores.get(self.key(i, j), (1., 1.))
                ranked.append((p, i, j))
        ranked.sort(key=lambda item: -item[0])
        return ranked


def _priorityMerge(S, P, visits, symbols, history, threshold, packed, Pcut, pTol,
                   maxSteps, pool, evaluate):
    """Try the queue until a current-model measurement passes or it empties."""
    queue = history.queue(S, symbols, threshold)
    for start in range(0, len(queue), REFIT_BATCH_SIZE):
        block = queue[start:start + REFIT_BATCH_SIZE]
        priorities = {(i, j): p for p, i, j in block}
        candidates = _refitPairwiseCandidates(
            S, P, visits, None, packed, Pcut, pTol=pTol, maxSteps=maxSteps,
            pairs=list(priorities), pool=pool)
        # Stable likelihood order for ties and untested endpoints.
        candidates.sort(key=lambda c: -priorities[c['ii'], c['jj']])
        for result in evaluate(candidates, S):
            if result['pv'] >= threshold:
                return _commitBestPairwiseMerge(S, P, visits, [result], Pcut)
    return None


def _refitPairwiseCandidates(S, P, SnumVis, sm, packedSeqs, Pcut,
                             pTol=1e-6, maxSteps=DEFAULT_STAGE4_MAX_STEPS, pairs=None, pool=None):
    """Merge and refit every pair of one symbol; most likely models first."""
    N = len(S)
    symbols = np.ascontiguousarray(S, dtype=np.int32)
    if pairs is None:
        iid = np.flatnonzero(symbols == sm).tolist()
        pairs = [(iid[a], iid[b]) for a in range(len(iid) - 1)
                 for b in range(a + 1, len(iid))]
    if not pairs:
        return []
    model = sparse.csr_matrix(P, dtype=np.float64)
    print(f'    refitting {len(pairs)} merged pair(s) of symbol {sm}')

    def fit(pair):
        ii, jj = pair
        fitted = _fitMergedPair(ii, jj, symbols, model, SnumVis, packedSeqs,
                                pTol=pTol, maxSteps=maxSteps)
        if fitted is None:                  # the end state cannot be reached
            dense = P.toarray() if sparse.issparse(P) else P
            _, PTest = _mergeStateJJtoII(ii, jj, N, SnumVis, dense, quiet=True)
            PFit, keep, ml, nUnreachable = _fitMergedTransitions(
                S, PTest, packedSeqs, pTol=pTol, maxSteps=maxSteps
            )
            index = np.flatnonzero(PFit)
            fitted = index, PFit.flat[index], keep, ml, nUnreachable
        index, value, keep, ml, nUnreachable = fitted
        return _RefittedPair(
            ii=ii, jj=jj, sm=S[ii] if sm is None else sm, ml=ml, nUnreachable=nUnreachable,
            refitted=True, N=N, Pcut=Pcut, keep=keep, index=index,
            value=value, SnumVisFrozen=SnumVis,
            packedSeqs=packedSeqs,
        )

    # The C code and numpy release the GIL, so threads run in parallel.
    if len(pairs) == 1:
        return [fit(pairs[0])]
    if pool is None:
        with ThreadPoolExecutor(max_workers=DEFAULT_REFIT_WORKERS) as workers:
            candidates = list(workers.map(fit, pairs))
    else:
        candidates = list(pool.map(fit, pairs))
    # Likelihoods are comparable only for models that miss equally many
    # sequences, so those come first in the order. The sort is stable.
    return sorted(candidates, key=lambda c: (c['nUnreachable'], -c['ml']))


def _canonicalPartition(labels):
    """Relabel a clustering by first appearance so equal partitions compare equal.

    ``fcluster`` at neighbouring thresholds very often returns the same
    partition under different label numbers. Canonicalizing lets the caller
    skip a repeat evaluation, each of which otherwise costs a full sampling
    run.
    """
    remap = {}
    out = []
    for lab in labels:
        lab = int(lab)
        if lab not in remap:
            remap[lab] = len(remap)
        out.append(remap[lab])
    return tuple(out)




def _stage3ClusterCandidates(D, iid, methods=("average", "complete", "single", "knn", "core"),
                             minClusterSize=3, maxCandidates=30):
    """Generate diverse, deterministic multi-state collapse candidates."""
    iid = tuple(int(x) for x in iid)
    k = len(iid)
    minClusterSize = int(minClusterSize)
    maxCandidates = int(maxCandidates)
    if minClusterSize < 3:
        raise ValueError("stage3MinClusterSize must be at least 3")
    if maxCandidates <= 0:
        raise ValueError("stage3MaxCandidatesPerSymbol must be positive")
    if k < minClusterSize:
        return []
    valid = {"average", "complete", "single", "knn", "core"}
    methods = tuple(str(method).lower() for method in methods)
    unknown = sorted(set(methods) - valid)
    if unknown:
        raise ValueError(f"unknown stage3Methods: {unknown}")
    D = np.asarray(D, dtype=np.float64)
    expected = k * (k - 1) // 2
    if D.size != expected:
        raise ValueError(f"D has {D.size} distances; expected {expected}")
    # Equal distances differ in the last digits, which would decide the order.
    D = np.round(D, 10)
    distanceMatrix = squareform(D)
    proposals = set()
    def add(localCluster):
        localCluster = tuple(sorted(int(x) for x in localCluster))
        if len(localCluster) >= minClusterSize:
            proposals.add(tuple(iid[index] for index in localCluster))
    for method in methods:
        if method not in {"average", "complete", "single"}:
            continue
        queue = [to_tree(linkage(D, method=method))]
        while queue:
            node = queue.pop(0)
            add(node.pre_order(lambda x: x.id))
            if not node.is_leaf():
                queue.append(node.left)
                queue.append(node.right)
    if "knn" in methods:
        neighbourOrder = np.argsort(distanceMatrix, axis=1, kind="stable")
        for nNeighbours in range(1, min(4, k)):
            nearest = []
            for row in range(k):
                ordered = [int(x) for x in neighbourOrder[row] if int(x) != row]
                nearest.append(set(ordered[:nNeighbours]))
            unseen = set(range(k))
            while unseen:
                component = {min(unseen)}
                frontier = set(component)
                while frontier:
                    row = frontier.pop()
                    linked = {other for other in unseen if other != row
                              and other in nearest[row] and row in nearest[other]}
                    new = linked - component
                    component.update(new)
                    frontier.update(new)
                unseen -= component
                add(component)
    if "core" in methods:
        core = list(range(k))
        add(core)
        while len(core) > minClusterSize:
            means = [np.mean([distanceMatrix[row, other] for other in core
                              if other != row]) for row in core]
            removeAt = max(range(len(core)), key=lambda pos: (means[pos], core[pos]))
            core.pop(removeAt)
            add(core)
    def priority(cluster):
        local = [iid.index(state) for state in cluster]
        distances = [distanceMatrix[local[a], local[b]]
                     for a in range(len(local) - 1)
                     for b in range(a + 1, len(local))]
        compactness = float(np.mean(distances)) if distances else 0.0
        return (-len(cluster), compactness, cluster)
    return sorted(proposals, key=priority)[:maxCandidates]

def _pooledLikelihoodOrder(S, P, visits, sm, Pcut, packedSeqs, pool):
    """Rank pooled merges after cutoff, with no transition updates.

    Keep just the indices. The dense scratch matrix is private to one worker;
    the sampled and committed merges are rebuilt from the frozen model.
    """
    symbols = np.ascontiguousarray(S, dtype=np.int32)
    states = np.flatnonzero(symbols == sm).tolist()
    pairs = [(i, j) for a, i in enumerate(states) for j in states[a+1:]]
    if len(pairs) < 2:
        return pairs
    seqs, counts = packedSeqs
    ip = ctypes.POINTER(ctypes.c_int)
    inputs = (len(seqs), seqs.ctypes.data_as(ip), len(counts), counts.ctypes.data_as(ip),
              len(S), symbols.ctypes.data_as(ip))

    def score(pair):
        i, j = pair
        _, merged = _mergeStateJJtoII(i, j, len(S), visits, P, quiet=True)
        matrix = np.ascontiguousarray(normP(merged, Pcut=Pcut), dtype=np.float64)
        missing, iterations = ctypes.c_int(), ctypes.c_int()
        # With maxIter=0 runSparseBW performs just its scaled forward pass.
        ll = lib.BWPOMMCSparse(
            *inputs, matrix.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            0.0, 0, ctypes.byref(missing), ctypes.byref(iterations))
        if missing.value < 0 or iterations.value != 0:
            raise RuntimeError("Forward likelihood calculation failed")
        # The native routine skips unreachable sequences. Compare coverage first.
        return missing.value, -ll

    keys = pool.map(score, pairs)
    return [pair for _, pair in sorted(zip(keys, pairs))]


def _selectivePairs(S, P, visits, sm, Pcut, order, width, scored, threshold):
    """Stop after the first passing block, counting cached pairs in their slots.

    The caller records scores before advancing beyond each block boundary.
    """
    for start in range(0, len(order), width):
        block = order[start:start + width]
        for i, j in block:
            cand = {'ii': i, 'jj': j, 'sm': sm}
            if (i, j) not in scored:
                mergedVisits, merged = _mergeStateJJtoII(i, j, len(S), visits, P)
                cand.update(P=normP(merged, Pcut=Pcut), SnumVis=mergedVisits)
            yield cand
        if start + width < len(order) and any(scored[key] >= threshold for key in block):
            return


def _iterFrozenPairwiseCandidates(S, P, SnumVis, symbols, Pcut):
    """Yield every same-symbol pair, each derived from one frozen model."""
    frozenS = np.asarray(S).copy()
    frozenP = np.asarray(P).copy()
    frozenSnumVis = list(SnumVis)
    N = len(frozenS)

    for sm in symbols:
        iid = np.where(sm == frozenS)[0]
        for i in range(len(iid) - 1):
            for j in range(i + 1, len(iid)):
                ii = int(iid[i])
                jj = int(iid[j])
                SnumVisTest, PTest = _mergeStateJJtoII(
                    ii, jj, N, frozenSnumVis, frozenP
                )
                yield {
                    'ii': ii,
                    'jj': jj,
                    'sm': sm,
                    'P': normP(PTest, Pcut=Pcut),
                    'SnumVis': SnumVisTest,
                }


def _sparsePairModel(S, candidate, epsilon=1e-10):
    """Prune normalized edges in the same state order as removeUnreachableStates."""
    rows, cols, values = candidate.connections()
    # The normal cutoff removes all tiny edges. If any remain, use the
    # original lost-mass summation, including its floating-point order.
    if np.any(values <= epsilon):
        states, dense, kept = removeUnreachableStates(
            S, candidate['P'], epsilon=epsilon, returniid=True)
        return states, sparse.csr_matrix(dense), kept
    mask = _reachableFromEdges(len(S), rows, cols)
    kept = np.flatnonzero(mask)
    new = np.full(len(S), -1, dtype=np.int32)
    new[kept] = np.arange(kept.size, dtype=np.int32)
    # Every successor of a reachable row is reachable. Filtering the sorted
    # edge list preserves CSR column order and requires no renormalization.
    use = mask[rows]
    indptr = np.empty(kept.size + 1, dtype=np.int32)
    indptr[0] = 0
    np.cumsum(np.bincount(new[rows[use]], minlength=kept.size), out=indptr[1:])
    model = sparse.csr_matrix((values[use], new[cols[use]], indptr),
                              shape=(kept.size, kept.size))
    return [S[i] for i in kept], model, kept.tolist()


def _applyPairwiseMerge(S, P, SnumVis, candidate, Pcut):
    """Apply one raw pair merge, then normalize and clean the result.

    A refitted candidate already carries its merged, refitted and normalized
    P, so only the orphaned states are removed.
    """
    if candidate.get('refitted'):
        if sparse.issparse(P):
            STest, PTest, retained = _sparsePairModel(S, candidate)
            visits = candidate.sparseVisits()
        else:
            STest, PTest, retained = removeUnreachableStates(
                S, candidate['P'], returniid=True
            )
            visits = candidate['SnumVis']
        # The follow-up ranking needs this exact mapping after the commit.
        candidate['retained'] = retained
        return STest, PTest, [visits[k] for k in retained]

    SnumVisTest, PTest = _mergeStateJJtoII(
        int(candidate['ii']), int(candidate['jj']), len(S), SnumVis, P
    )
    PTest = normP(PTest, Pcut=Pcut)
    STest, PTest, retained = removeUnreachableStates(
        S, PTest, returniid=True
    )
    SnumVisTest = [SnumVisTest[k] for k in retained]
    return STest, PTest, SnumVisTest


def _rankAcceptablePairwiseCandidates(results, pValue):
    """Order one symbol's acceptable pairs, highest pv first."""
    acceptable = [
        result for result in results if result['pv'] >= pValue
    ]
    # Stable sort: ties keep generation order, so the sweep is deterministic.
    return sorted(acceptable, key=lambda cand: cand['pv'], reverse=True)


def _commitBestPairwiseMerge(S, P, SnumVis, ranked, Pcut, *, replay=None):
    """Merge a symbol's best acceptable pair on its sweep measurement.

    The pair was scored against the frozen model, which still carries the
    states the merge orphans. Dropping unreachable states cannot change the
    distribution over sequences, so that measurement describes the committed
    model too and no confirming sampling run is made.

    Rank-only accelerator batches return p-values without the sampled null,
    so for those `replay` recomputes PBs and PbT for the winning pair alone.
    """
    best = ranked[0]
    print(
        f" Merging pair ({best['ii']}, {best['jj']}) for symbol "
        f"{best['sm']} with pv={best['pv']:.4f}"
    )
    STest, PTest, SnumVisTest = _applyPairwiseMerge(S, P, SnumVis, best, Pcut)

    if best.get('PBs') is None:
        if replay is None:
            raise ValueError(
                "rank-only candidates need a replay to recover PBs and PbT"
            )
        pvBest, PBsBest, PbTBest = replay(best)
    else:
        pvBest, PBsBest, PbTBest = (
            float(best['pv']), best['PBs'], float(best['PbT'])
        )

    return {
        'S': STest,
        'P': PTest,
        'SnumVis': SnumVisTest,
        'pv': pvBest,
        'PBs': PBsBest,
        'PbT': PbTBest,
        'candidate': best,
    }


def NGramPOMMSearch(osIn, pValue=pValue, stateMergeParam=(1.0, 0.1, 0.1), Pcut=0.001,
                    stateMergeMethod="multiview",
                    nSample=nSamples, ngramStart=1, fnSave=None,
                    samplingBackend="auto", samplingDevice=None, samplingSeed=None,
                    samplingBatchSize=None, sequenceBackend="auto",
                    sequenceDevice=None, bwBackend="auto", bwDevice=None,
                    bwSeed=None, bwMaxSteps=10000, bwPTol=1e-6,
                    bwIterationsPerDispatch=50, bwMemoryBudgetBytes=None,
                    stage3Methods=("average", "complete", "single", "knn", "core"),
                    stage3MaxCandidatesPerSymbol=30, stage3MinClusterSize=3,
                    stage3RepeatAfterMerge=True, refitAfterMerge=None,
                    mergeSteps=None, nullSampler=None, ngramPValue=None,
                    pairSelectionSize=None, pairHistory="auto", stage4MaxSteps=DEFAULT_STAGE4_MAX_STEPS,
                    refitWorkers=DEFAULT_REFIT_WORKERS,
                    stage4Schedule=None, sparseStage4=None,
                    stage4FirstPass="auto", plannedGroups=True):

    """Default to S9: refit at 0.9, 0.5, 0.2, then use pair priority at pValue.

    With fnSave, checkpoint at threshold boundaries and at the first safe
    save point after ten minutes since the last write or restart (H2).

    Stage 4 defaults to R4: full sparse CPU refits before ranking, with a
    500-iteration cap per candidate. Pass stage4MaxSteps=None
    to inherit bwMaxSteps instead; earlier stages always use bwMaxSteps.
    refitWorkers defaults to the available physical cores detected at startup.
    An explicit positive integer overrides the pool size without changing batches.
    stage4Schedule defaults to G1c for exact refitted pairs, baseline otherwise.
    Set "baseline" for the old schedule. Earlier stages and the final test
    are unaffected.
    G3 keeps exact refitted pair models in CSR between commits by default.
    Pass sparseStage4=False for dense maintenance. Checkpoints and returned
    matrices remain dense either way.
    stage4FirstPass caps G1c only for Stage 4 pairs at the first exploratory
    threshold: G5a=5000 (default), G5b=2500, G5c=1000, G5d=2000 draws.
    Set stage4FirstPass=None to restore uncapped G1c sampling.
    H1: plannedGroups=True (default) uses R4 for Stage 2/3 group fits, with
    streaming fallback. The results are bitwise the same as with False.
    """
    if plannedGroups and not hasattr(lib, "BWPOMMCPlannedGroup"):
        raise RuntimeError("Rebuild libPOMM.so for H1 support")
    if type(refitWorkers) is not int or refitWorkers < 1:
        raise ValueError("refitWorkers must be a positive integer")
    if stage4MaxSteps is None:
        stage4MaxSteps = bwMaxSteps
    elif type(stage4MaxSteps) is not int or not 1 <= stage4MaxSteps <= 2147483647:
        raise ValueError("stage4MaxSteps must be a positive 32-bit integer or None")
    nullSampler = _resolveNullSampler(nullSampler)
    if refitAfterMerge is None:
        # Pooled selection and the legacy sampler remain explicit opt-outs.
        refitAfterMerge = pairSelectionSize is None and nullSampler == 'exact'
    if stage4Schedule is None:
        stage4Schedule = (DEFAULT_STAGE4_SCHEDULE if refitAfterMerge and nullSampler == "exact"
                          else "baseline")
    if stage4Schedule not in STAGE4_SCHEDULES:
        raise ValueError(f"Unknown stage4Schedule: {stage4Schedule}")
    stage4FirstPass = _resolveFirstPass(stage4Schedule, stage4FirstPass)
    if stage4Schedule != "baseline" and (not refitAfterMerge or nullSampler != "exact"):
        raise ValueError("G1 schedules require exact sampling with refitAfterMerge=True")
    if sparseStage4 is None:
        sparseStage4 = refitAfterMerge and nullSampler == "exact"
    if sparseStage4 and (not refitAfterMerge or nullSampler != "exact"):
        raise ValueError("G3 requires exact sampling with refitAfterMerge=True")
    pairLooks, pairError = _samplingLooks(nSample, not refitAfterMerge, stage4Schedule)
    if pairHistory == 'auto':
        pairHistory = 'priority' if refitAfterMerge and nullSampler == 'exact' else None

    if pairSelectionSize is not None:
        if refitAfterMerge:
            raise ValueError("pairSelectionSize requires refitAfterMerge=False")
        if type(pairSelectionSize) is not int or pairSelectionSize < 1:
            raise ValueError("pairSelectionSize must be a positive integer or None")

    (samplingBackend, samplingDevice, sequenceBackend, sequenceDevice,
     bwBackend, bwDevice) = _resolvePOMMBackends(
        samplingBackend, samplingDevice, sequenceBackend, sequenceDevice,
        bwBackend, bwDevice, announce=True
    )

    if samplingSeed is None:
        now = time.time_ns()
        samplingSeed = int((now ^ (now >> 32) ^ os.getpid()) & 0xFFFFFFFF)
        print(f'Sampling random seed (current time): {samplingSeed}')
    else:
        samplingSeed = int(samplingSeed)
        print(f'Sampling random seed: {samplingSeed}')

    if bwSeed is None:
        now = time.time_ns()
        bwSeed = int((now ^ (now >> 32) ^ os.getpid()) & 0xFFFFFFFF)
        print(f'Baum-Welch random seed (current time): {bwSeed}')
    else:
        bwSeed = int(bwSeed)
        print(f'Baum-Welch random seed: {bwSeed}')

    if pairHistory is not None:
        if pairHistory not in ('reject', 'filter', 'priority'):
            raise ValueError("pairHistory must be 'reject', 'filter', 'priority' or None")
        if not refitAfterMerge or nullSampler != 'exact':
            raise ValueError("pairHistory requires refitAfterMerge=True and nullSampler='exact'")
    history = None
    print(f'Null distribution of P_b: {nullSampler} sampler')
    if sparseStage4:
        print("Stage 4: G3 sparse model maintenance")
    if refitAfterMerge:
        print(f'Stage 4: R4 full CPU refits (max {stage4MaxSteps} BW iterations, '
              f'{refitWorkers} workers, batch size {REFIT_BATCH_SIZE})')
    packedObservations = (prepareExactObservations(osIn)
                          if nullSampler == 'exact' else None)

    def samplePV(*args, final=False, **kwargs):
        """Test one model; merges may be decided on fewer samples."""
        return getPVSampledSeqsPOMM(
            *args, nullSampler=nullSampler, observations=packedObservations,
            threshold=None if final else pValue_intermediate, **kwargs)

    def writeCheckpoint(*args, **kwargs):
        saveIntermediateData(*args, nullSampler=nullSampler, pairHistory=history,
                             stage4MaxSteps=stage4MaxSteps, stage4Schedule=stage4Schedule,
                             stage4FirstPass=stage4FirstPass, **kwargs)

    nextCheckpoint = time.monotonic() + _CHECKPOINT_INTERVAL_S

    def saveCheckpoint(*args, force=False, **kwargs):
        nonlocal nextCheckpoint
        if not force and time.monotonic() < nextCheckpoint:
            return
        cache = kwargs.get('pairwise_pvs')
        if cache and cache.get('pvs') and cache.get('model') is None:
            # Hash only when persisting scores, not on every sparse commit.
            cache['model'] = _modelFingerprint(S, P, refitTag)
        writeCheckpoint(*args, **kwargs)
        nextCheckpoint = time.monotonic() + _CHECKPOINT_INTERVAL_S

    print('Constructing POMM with nGram transition diagram...')
    flag = 0
    maxNG = 200

    if not 0.0 <= pValue <= 1.0:
        raise ValueError("pValue must be between 0 and 1")
    if not isinstance(ngramStart, int) or not 1 <= ngramStart < maxNG:
        raise ValueError(f"ngramStart must be an integer in [1, {maxNG})")
    if stateMergeMethod not in ("multiview", "dendrogram", "threshold"):
        raise ValueError(
            "stateMergeMethod must be 'multiview', 'dendrogram', or 'threshold', "
            f"got {stateMergeMethod!r}"
        )
    if mergeSteps is None:
        mergeSteps = mergeStepsDefault if pairHistory == 'priority' else _fullMergeSteps
    if any(not 0.0 < step <= 1.0 for step in mergeSteps):
        raise ValueError("mergeSteps must be between 0 and 1")
    # From the highest threshold down, ending with pValue itself.
    steps = sorted({float(step) for step in mergeSteps if step > pValue},
                   reverse=True) + [pValue]
    # Remember the original threshold before a checkpoint truncates steps.
    firstThreshold = steps[0] if len(steps) > 1 else None
    # An n-gram model that barely passes leaves little tolerance to spend on
    # merging, and one that is longer than needed has more states to merge.
    if ngramPValue is None:
        ngramPValue = ngramPValueDefault if len(steps) > 1 else pValue
    if int(stage3MinClusterSize) < 3:
        raise ValueError("stage3MinClusterSize must be at least 3")
    if int(stage3MaxCandidatesPerSymbol) <= 0:
        raise ValueError("stage3MaxCandidatesPerSymbol must be positive")

    # A merge test is fully determined by the base model and the set of states
    # being collapsed. modelVersion identifies the base model: it advances on
    # every change to the working model, so a key from an older model is never
    # consulted. rejectedMerges then lets step (3) skip collapses that step (2)
    # (or an earlier branch) already ruled out on the very same model, each of
    # which would otherwise cost a full sampling run.
    modelVersion = 0
    rejectedMerges = set()

    # Keep pooled and refitted checkpoint scores separate.
    refitTag = ('refit' if refitAfterMerge else 'pooled-v2') + nullSampler
    if stage4Schedule != "baseline":
        refitTag += '-' + stage4Schedule
        print(f'Stage 4 {stage4Schedule}: cumulative draws {pairLooks + [nSample]}')
    if stage4FirstPass is not None:
        refitTag += '-' + stage4FirstPass
    if refitAfterMerge:
        print('Transition probabilities are refitted after every merge.')
    if pairSelectionSize:
        print(f'Pooled pairs: likelihood order, best p in first passing block of {pairSelectionSize}.')
    if refitAfterMerge or pairSelectionSize:
        packedSeqs = _packSequencesBW(*getUniqueSequences(osIn)[:2])

    def refit(Sm, SnumVisM, PM):
        """Refit a raw merged model, or return it unchanged if switched off."""
        if not refitAfterMerge:
            return SnumVisM, PM
        SnumVisM, PM, _, _ = _refitMergedModel(
            Sm, PM, SnumVisM, packedSeqs, pTol=bwPTol, maxSteps=bwMaxSteps
        )
        return SnumVisM, PM
        
    pValue_intermediate = min(1.0, pValue + 0.005)
    print(f'\nIntermediate pValue_intermediate = {pValue_intermediate}. Final pValue: {pValue}')
        
    ###
    # (1) find the degree of the N-gram model
    ###

    if fnSave is not None:
        fnSaveIntermediate = f'{fnSave}.inter.dat'
        print(f'Results will be saved to {fnSave}')
        print(f'    Intermediate results for continuation are saved to {fnSaveIntermediate}')
        if os.path.exists(fnSaveIntermediate):
            print(f' Intermediate file exists. Continuing. For a fresh start, delete {fnSaveIntermediate}')
            _checkCheckpointSampler(fnSaveIntermediate, nullSampler, stage4MaxSteps,
                                    stage4Schedule=stage4Schedule, stage4FirstPass=stage4FirstPass)
            (ngStart, ngFinal, S, P, SnumVis, pv, PBs, PbT,
             sm_markov, sm_merged, sm_deleted,
             pairwise_complete,
             pairwise_pvs) = readIntermediateData(fnSaveIntermediate)
            if ngFinal > 0:
                with open(fnSaveIntermediate, 'rb') as checkpoint:
                    history = pickle.load(checkpoint).get('pairHistory')
                if history is not None and (history.mode != pairHistory or
                        history.cutoff != max(0., pValue - 0.005) or len(history.ids) != len(S)):
                    raise ValueError("Checkpoint pair history does not match search settings")
                # A file without a step was already merging at pValue.
                stepSaved = _readMergeStep(fnSaveIntermediate)
                steps = [step for step in steps
                         if stepSaved is not None and step <= stepSaved
                         ] or [pValue]
        else:
            ngFinal = 0
            ngStart = ngramStart
            S = P = SnumVis = pv = PBs = PbT = None
            sm_markov, sm_merged, sm_deleted = [], [], []
            pairwise_complete = False
            pairwise_pvs = None
            saveCheckpoint(ngStart, ngFinal, S, P, SnumVis, pv, PBs, PbT,
                           sm_markov, sm_merged, sm_deleted, fnSaveIntermediate, force=True)
    else:
        fnSaveIntermediate = None
        ngFinal = 0
        ngStart = ngramStart
        S = P = SnumVis = pv = PBs = PbT = None
        sm_markov, sm_merged, sm_deleted = [], [], []
        pairwise_complete = False
        pairwise_pvs = None


    if ngFinal == 0:
        ngStart0 = ngStart
        # This also gives a meaningful value when a resumed search has already
        # exhausted range(ngStart0, maxNG).
        ng = ngStart0 - 1
        best = None        # accepted model with the highest p so far
        for ng in range(ngStart0, maxNG):
            print('\nTesting nGram size ng = ', ng)
            S, P, SnumVis = constructNGramPOMMC(osIn, ng)
            P = normP(P, Pcut=Pcut)
            pv, PBs, PbT = samplePV(
                S, P, osIn, nSample=nSample, samplingBackend=samplingBackend,
                samplingDevice=samplingDevice, samplingSeed=samplingSeed,
                samplingBatchSize=samplingBatchSize,
                sequenceBackend=sequenceBackend, sequenceDevice=sequenceDevice,
                final=True
            )
            print(f' Pb sampled range=({PBs.min():.3f}, {PBs.max():.3f}) seq Pb= {PbT:.3f}')                  
            print(' S=', S)
            if pv >= pValue_intermediate:
                print(f' Accepted pv= {pv:.3f}')
                flag = 1
                if best is None:
                    ngFirst = ng
                if best is None or pv > best[4]:
                    best = (ng, S, P, SnumVis, pv, PBs, PbT)
                if pv >= ngramPValue or ng >= ngFirst + ngramExtra:
                    break
                print(f' Trying a longer nGram for pv >= {ngramPValue}')
            else:
                print(f' Rejected pv= {pv:.3f}')

            if fnSaveIntermediate is not None and best is None:
                # ng was tested and rejected: resume from ng + 1, not ng.
                ngStart = ng + 1
                saveCheckpoint(ngStart, ngFinal, S, P, SnumVis, pv, PBs, PbT,
                                     sm_markov, sm_merged, sm_deleted, fnSaveIntermediate)

        if flag == 0:
            print('WARNING: in NGramPOMMSearch: no NGram model accepted up until ng=', ng)
            return S, P, pv, PBs, PbT
        ng, S, P, SnumVis, pv, PBs, PbT = best
        print(f'Merging starts from nGram size ng = {ng}, pv= {pv:.3f}, len(S)={len(S)}')

        # Record the accepted degree unconditionally (not only when saving),
        # so the fnSave=None path carries the same state.
        ngStart = ng
        ngFinal = ng

    else:
        # Resumed past the degree search: the loop never ran in this call, so
        # restore ng from the saved final degree. Without this, ng is
        # undefined below (getUniqueSequencesByStartSymbol, saveNGramPOMMSearchRes).
        ng = ngFinal

    # get all unique sequences of length ng
    seqDict, symU = getUniqueSequencesByStartSymbol(osIn, ng + 1)
    if pairHistory and history is None:
        history = _PairHistory(len(S), pairHistory, pValue)

    # Stages (2) to (4) are repeated while the merging threshold goes down to
    # pValue. At a single low threshold the symbols tested first use up the
    # tolerance of the test, and many merges that cost nothing fail afterwards.
    for iStep, pValueStep in enumerate(steps):
        lastStep = iStep == len(steps) - 1
        priorityPass = lastStep and pairHistory == 'priority'
        pValue_intermediate = min(1.0, pValueStep + 0.005)
        if not lastStep and pv < pValue_intermediate:
            continue        # the model is already below this step
        # A merge rejected at a higher threshold may be acceptable now.
        rejectedMerges = set()
        # One save per actual threshold transition. Do not overwrite a
        # resumed mid-threshold checkpoint just because the process restarted.
        if fnSaveIntermediate is not None and (iStep > 0 or flag == 1):
            saveCheckpoint(ngStart, ngFinal, S, P, SnumVis, pv, PBs, PbT,
                           sm_markov, sm_merged, sm_deleted, fnSaveIntermediate,
                           mergeStep=pValueStep, force=True)
        print(f'\nMerging states with pv >= {pValue_intermediate:.4f}, '
              f'len(S)={len(S)}')

        ###
        # (2) Testing Markov symbols
        ###

        # Testing merging all states with the symbol to find symbols that only need one state
        print('Testing merging all states with the same symbol...')
        for sm in (() if priorityPass else symU):

            if sm in sm_markov:
                print(f'    sym {sm} already tested. skipping')
                continue

            N = len(S)
            iid = np.where(sm == np.array(S))[0]

            if len(iid) <= 1:
                sm_markov.append(sm)   # record trivial cases too, so resume skips them
                if fnSaveIntermediate is not None:
                    saveCheckpoint(ngStart, ngFinal, S, P, SnumVis, pv, PBs, PbT,
                                         sm_markov, sm_merged, sm_deleted, fnSaveIntermediate, mergeStep=pValueStep)
                continue

            print(' ')
            print(' merging all states for sym  = ', sm)

            fitted = None
            if refitAfterMerge:         # only the connections are handled
                model = sparse.csr_matrix(P)
                model.sort_indices()
                fitted = _refitMergedGroup(
                    iid, np.ascontiguousarray(S, dtype=np.int32), model,
                    SnumVis, packedSeqs, Pcut, pTol=bwPTol, maxSteps=bwMaxSteps,
                    plannedGroup=plannedGroups,
                )
            if fitted is not None:
                PTest = fitted if nullSampler == 'exact' else fitted['P']
            else:
                SnumVisTest, PTest = _mergeStateGroup(iid, N, SnumVis, P)
                SnumVisTest, PTest = refit(S, SnumVisTest, PTest)
                PTest = normP(PTest, Pcut=Pcut if refitAfterMerge else 0.0)

            pvTest, PBsTest, PbTTest = samplePV(
                S, PTest, osIn, nSample=nSample,
                samplingBackend=samplingBackend, samplingDevice=samplingDevice,
                samplingSeed=samplingSeed, samplingBatchSize=samplingBatchSize,
                sequenceBackend=sequenceBackend, sequenceDevice=sequenceDevice
            )
            print(f'     pv= {pvTest:.3f} Pb sampled range=('
                  f'{PBsTest.min():.3f}, {PBsTest.max():.3f}) seq Pb= {PbTTest:.3f}')

            if pvTest >= pValue_intermediate:
                print(' Markov symbol. Mergers accepted. \n')
                if fitted is not None:
                    if nullSampler == 'exact':
                        PTest = fitted['P']
                    SnumVisTest = fitted['SnumVis']
                S, P, iids = removeUnreachableStates(S, PTest, returniid=True)
                if history:
                    history.advance(iids, [iid])
                SnumVis = [SnumVisTest[k] for k in iids]
                pv, PBs, PbT = pvTest, PBsTest, PbTTest
                modelVersion += 1
            else:
                print(' Mergers rejected.\n')
                # Step (3) starts from this same model and its first test for this
                # symbol is the identical all-states collapse; record the rejection
                # so it is not sampled twice.
                rejectedMerges.add(
                    (modelVersion, frozenset(int(x) for x in iid))
                )

            sm_markov.append(sm)
            if fnSaveIntermediate is not None:
                saveCheckpoint(ngStart, ngFinal, S, P, SnumVis, pv, PBs, PbT,
                                     sm_markov, sm_merged, sm_deleted, fnSaveIntermediate, mergeStep=pValueStep)

        ###
        # (3) Merging states.
        ###

        # Clustering and merging states with the same symbol and similar
        # distributions of future sequences. This is the only stage that can make
        # multi-way merges: step (4) moves pairwise, so a k-way collapse is
        # reachable there only if every intermediate pairwise merge also passes.
        # Whatever step (3) misses may be out of reach entirely.
        S0 = S.copy()
        SnumVis0 = SnumVis.copy()
        P0 = P.copy()
        pv0 = pv
        PBs0 = PBs
        PbT0 = PbT

        mmax, mmin, step = stateMergeParam
        if step <= 0:
            raise ValueError("step must be positive")
        if mmax < mmin:
            raise ValueError("stateMergeParam requires mmax >= mmin")

        mParams = []
        vv = mmax
        while vv >= mmin - 1e-12:
            mParams.append(vv)
            vv -= step

        def tv_dist(u, v):
            return 0.5 * np.sum(np.abs(u - v))

        for sm in (() if priorityPass else symU):

            if sm in sm_merged:
                print(f'    sym {sm} has done merger tests. Skipping')
                continue

            N = len(S)
            iid = np.where(sm == np.array(S))[0]

            if len(iid) <= 1:
                sm_merged.append(sm)
                if fnSaveIntermediate is not None:
                    saveCheckpoint(ngStart, ngFinal, S0, P0, SnumVis0,
                                         pv0, PBs0, PbT0, sm_markov, sm_merged,
                                         sm_deleted, fnSaveIntermediate, mergeStep=pValueStep)
                continue

            uSeqs = seqDict[sm]
            if len(uSeqs) == 0:
                sm_merged.append(sm)
                if fnSaveIntermediate is not None:
                    saveCheckpoint(ngStart, ngFinal, S0, P0, SnumVis0,
                                         pv0, PBs0, PbT0, sm_markov, sm_merged,
                                         sm_deleted, fnSaveIntermediate, mergeStep=pValueStep)
                continue

            S = S0.copy()
            SnumVis = SnumVis0.copy()
            P = P0.copy()

            # Fingerprint each state carrying this symbol by its distribution over
            # observed continuations. Depends only on the frozen (S0, P0), so it is
            # computed once per symbol rather than once per candidate clustering.
            if sequenceBackend.lower() == "c":
                Pseqs = _continuationProbabilities(S, P, uSeqs, iid)
            else:
                raise ValueError("C-only build: only sequenceBackend='c' is supported")

            row_sums = Pseqs.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1.0
            X = Pseqs / row_sums

            D = pdist(X, metric=tv_dist)
            Z = linkage(D, method='average')

            if stateMergeMethod == "multiview":
                stage3Pass = 0
                while True:
                    stage3Pass += 1
                    S, P, SnumVis = S0.copy(), P0.copy(), SnumVis0.copy()
                    N = len(S)
                    iid = np.where(sm == np.array(S))[0]
                    if len(iid) < int(stage3MinClusterSize):
                        break
                    if stage3Pass > 1:
                        if sequenceBackend.lower() != "c":
                            raise ValueError("C-only build: only sequenceBackend='c' is supported")
                        Pseqs = _continuationProbabilities(S, P, uSeqs, iid)
                        row_sums = Pseqs.sum(axis=1, keepdims=True)
                        row_sums[row_sums == 0] = 1.0
                        D = pdist(Pseqs / row_sums, metric=tv_dist)
                    candidates = _stage3ClusterCandidates(
                        D, iid, methods=stage3Methods,
                        minClusterSize=stage3MinClusterSize,
                        maxCandidates=stage3MaxCandidatesPerSymbol,
                    )
                    print(f'\n Multi-view merge pass {stage3Pass} for sym = {sm}: '
                          f'{len(candidates)} candidate group(s) from {len(iid)} states')
                    rawP, rawSnumVis = P.copy(), SnumVis.copy()
                    pvBest, PBsBest, PbTBest = pv0, PBs0, PbT0
                    consumedStates, acceptedClusters = set(), []
                    nTested = nSkipped = 0
                    rawModel = None         # rawP as connections
                    for cluster in candidates:
                        cluster = list(cluster)
                        if consumedStates.intersection(cluster):
                            nSkipped += 1
                            continue
                        key = (modelVersion, frozenset(cluster))
                        if key in rejectedMerges:
                            nSkipped += 1
                            continue
                        fitted = None
                        if refitAfterMerge:
                            if rawModel is None:
                                rawModel = sparse.csr_matrix(rawP)
                                rawModel.sort_indices()
                            fitted = _refitMergedGroup(
                                cluster, np.ascontiguousarray(S, dtype=np.int32),
                                rawModel, rawSnumVis, packedSeqs, Pcut,
                                pTol=bwPTol, maxSteps=bwMaxSteps,
                                plannedGroup=plannedGroups,
                            )
                        if fitted is not None:
                            # The exact sampler accepts the sorted sparse connections.
                            PTest = fitted if nullSampler == 'exact' else fitted['P']
                        else:
                            SnumVisTest, PTestRaw = _mergeStateGroup(
                                cluster, N, rawSnumVis, rawP)
                            SnumVisTest, PTestRaw = refit(S, SnumVisTest, PTestRaw)
                            PTest = normP(PTestRaw.copy(), Pcut=Pcut)
                        pvTest, PBsTest, PbTTest = samplePV(
                            S, PTest, osIn, nSample=nSample,
                            samplingBackend=samplingBackend,
                            samplingDevice=samplingDevice, samplingSeed=samplingSeed,
                            samplingBatchSize=samplingBatchSize,
                            sequenceBackend=sequenceBackend, sequenceDevice=sequenceDevice,
                        )
                        nTested += 1
                        print(f'  cluster {cluster}: pv={pvTest:.4f} '
                              f'(need >= {pValue_intermediate:.4f})')
                        if pvTest < pValue_intermediate:
                            rejectedMerges.add(key)
                            continue
                        if fitted is not None:
                            PTestRaw = fitted['rawP']
                            SnumVisTest = fitted['SnumVis']
                        rawP, rawSnumVis = PTestRaw, SnumVisTest
                        rawModel = None
                        pvBest, PBsBest, PbTBest = pvTest, PBsTest, PbTTest
                        acceptedClusters.append(cluster)
                        consumedStates.update(cluster)
                        modelVersion += 1
                    if not acceptedClusters:
                        print(f' sym {sm}: no multi-view collapse accepted in '
                              f'{nTested} test(s) ({nSkipped} skipped).\n')
                        break
                    PFinal = normP(rawP.copy(), Pcut=Pcut)
                    S, P, retained = removeUnreachableStates(S, PFinal, returniid=True)
                    SnumVis = [rawSnumVis[index] for index in retained]
                    if history:
                        history.advance(retained, acceptedClusters)
                    S0, P0, SnumVis0 = S.copy(), P.copy(), SnumVis.copy()
                    pv0, PBs0, PbT0 = pvBest, PBsBest, PbTBest
                    modelVersion += 1
                    print(f' sym {sm}: merged {len(acceptedClusters)} multi-view '
                          f'cluster(s) in {nTested} test(s). len(S)={len(S)}\n')
                    if not stage3RepeatAfterMerge:
                        break

            elif stateMergeMethod == "dendrogram":
                # Descend the linkage tree from the root. Each node is a candidate
                # collapse of all its leaves into one state. Accept and stop
                # descending, or reject and test its two children instead. Accepted
                # collapses accumulate in raw (unnormalized) form so the running
                # model matches merging them all and normalizing once; the state
                # indices in S stay valid because unreachable states are only
                # removed after the descent finishes.
                print(f'\n Descending merge tree for sym = {sm} '
                      f'({len(iid)} states)')

                rawP = P0.copy()
                rawSnumVis = SnumVis0.copy()
                pvBest, PBsBest, PbTBest = pv0, PBs0, PbT0
                acceptedClusters = []
                nTested = nSkipped = 0

                def testCollapse(cluster):
                    """Sample the model that results from collapsing ``cluster``."""
                    SnumVisTest, PTestRaw = _mergeStateGroup(
                        cluster, N, rawSnumVis, rawP
                    )
                    SnumVisTest, PTestRaw = refit(S, SnumVisTest, PTestRaw)
                    PTest = normP(PTestRaw.copy(), Pcut=Pcut)
                    pvTest, PBsTest, PbTTest = samplePV(
                        S, PTest, osIn, nSample=nSample,
                        samplingBackend=samplingBackend,
                        samplingDevice=samplingDevice,
                        samplingSeed=samplingSeed,
                        samplingBatchSize=samplingBatchSize,
                        sequenceBackend=sequenceBackend,
                        sequenceDevice=sequenceDevice
                    )
                    print(f'  cluster {cluster}: pv={pvTest:.4f} '
                          f'(need >= {pValue_intermediate:.4f})'
                          f'  Pb sampled range=({PBsTest.min():.3f}, '
                          f'{PBsTest.max():.3f}) seq Pb={PbTTest:.3f}')
                    return pvTest, PBsTest, PbTTest, SnumVisTest, PTestRaw

                # Two ways to squeeze more out of this descent were implemented and
                # measured on four datasets; both accepted nothing, so neither is
                # here. Retrying an ancestor after a descendant is accepted fired on
                # every symbol and never passed: a leaf peeled off at the top of the
                # tree is the most distinct state there is, and the sampled test
                # agrees decisively (pv=0.0000, not marginal). Repeating the whole
                # per-symbol sweep to a fixed point also gained nothing for 5-15%
                # more sampling. What step (4) goes on to find is limited by the
                # shape of the tree, not by a stale model: a binary tree over k
                # leaves has only k-1 internal nodes, so this descent tests at most
                # k-1 clusters and can never reach all k(k-1)/2 pairs. For one
                # 4-state symbol, step (4) found five of six pairs acceptable at
                # pv~0.08-0.10 while only the sibling pair was a candidate here.
                # Step (4) is the exhaustive backstop and no reordering replaces it.
                queue = [to_tree(Z)]
                while queue:
                    node = queue.pop(0)
                    leaves = node.pre_order(lambda x: x.id)
                    if len(leaves) < 2:
                        continue

                    cluster = [int(iid[k]) for k in leaves]
                    key = (modelVersion, frozenset(cluster))

                    if key in rejectedMerges:
                        nSkipped += 1
                        print(f'  cluster {cluster}: already rejected for this '
                              f'model, descending without resampling')
                        queue.append(node.left)
                        queue.append(node.right)
                        continue

                    (pvTest, PBsTest, PbTTest,
                     SnumVisTest, PTestRaw) = testCollapse(cluster)
                    nTested += 1

                    if pvTest < pValue_intermediate:
                        print('   rejected: descending into subtrees')
                        rejectedMerges.add(key)
                        queue.append(node.left)
                        queue.append(node.right)
                        continue

                    print(f'   accepted: {len(cluster)} states -> 1')
                    rawP = PTestRaw
                    rawSnumVis = SnumVisTest
                    pvBest, PBsBest, PbTBest = pvTest, PBsTest, PbTTest
                    acceptedClusters.append(cluster)
                    modelVersion += 1

                if acceptedClusters:
                    # pvBest belongs to the last accepted candidate, which is the
                    # accumulated model; later rejections left rawP untouched.
                    PFinal = normP(rawP.copy(), Pcut=Pcut)
                    S, P, iids = removeUnreachableStates(S, PFinal, returniid=True)
                    SnumVis = [rawSnumVis[k] for k in iids]
                    if history:
                        history.advance(iids, acceptedClusters)
                    S0 = S.copy()
                    P0 = P.copy()
                    SnumVis0 = SnumVis.copy()
                    pv0, PBs0, PbT0 = pvBest, PBsBest, PbTBest
                    modelVersion += 1
                    print(f' sym {sm}: merged {len(acceptedClusters)} cluster(s) '
                          f'in {nTested} test(s) ({nSkipped} skipped). '
                          f'len(S)={len(S)}\n')
                else:
                    print(f' sym {sm}: no collapse accepted in {nTested} test(s) '
                          f'({nSkipped} skipped).\n')

            else:
                testedPartitions = set()

                for mergeClusterDistThreshod in mParams:

                    S = S0.copy()
                    SnumVis = SnumVis0.copy()
                    P = P0.copy()

                    PTest = P.copy()
                    SnumVisTest = SnumVis.copy()

                    print(f'\nTesting mergeClusterDistThreshod: {mergeClusterDistThreshod:.4f}')
                    print(' ')
                    print(' merging states for sym  = ', sm)

                    labels = fcluster(Z, t=mergeClusterDistThreshod,
                                      criterion='distance')

                    print(" cluster labels =", labels)

                    # Neighbouring thresholds routinely produce the same partition,
                    # and the coarsest one repeats the all-states collapse step (2)
                    # already tested. Each repeat would cost a full sampling run.
                    signature = _canonicalPartition(labels)
                    if signature in testedPartitions:
                        print(' Same partition as an earlier threshold. Skipping.')
                        continue
                    testedPartitions.add(signature)

                    clusterKey = (
                        modelVersion,
                        frozenset(int(iid[k]) for k in range(len(iid))),
                    )
                    if (len(set(labels)) == 1
                            and clusterKey in rejectedMerges):
                        print(' All-states collapse already rejected for this '
                              'model. Skipping.')
                        continue

                    for ll in set(labels):
                        kkd = np.where(np.array(labels) == ll)[0]
                        if len(kkd) < 2:
                            continue

                        ii = iid[kkd[0]]
                        for j in range(1, len(kkd)):
                            jj = iid[kkd[j]]
                            SnumVisTest, PTest = _mergeStateJJtoII(
                                ii, jj, N, SnumVisTest, PTest
                            )

                    SnumVisTest, PTest = refit(S, SnumVisTest, PTest)
                    PTest = normP(PTest, Pcut=Pcut)
                    pvTest, PBsTest, PbTTest = samplePV(
                        S, PTest, osIn, nSample=nSample,
                        samplingBackend=samplingBackend, samplingDevice=samplingDevice,
                        samplingSeed=samplingSeed, samplingBatchSize=samplingBatchSize,
                        sequenceBackend=sequenceBackend, sequenceDevice=sequenceDevice
                    )
                    print(f'     pv= {pvTest:.3f} Pb sampled range=('
                          f'{PBsTest.min():.3f}, {PBsTest.max():.3f}) seq Pb= {PbTTest:.3f}')

                    if pvTest >= pValue_intermediate:
                        print(' Mergers accepted. \n')
                        S, P, iids = removeUnreachableStates(S, PTest, returniid=True)
                        if history:
                            history.advance(iids, [iid[labels == ll] for ll in set(labels)
                                                   if np.count_nonzero(labels == ll) > 1])
                        SnumVis = [SnumVisTest[k] for k in iids]
                        S0 = S.copy()
                        P0 = P.copy()
                        SnumVis0 = SnumVis.copy()
                        pv0, PBs0, PbT0 = pvTest, PBsTest, PbTTest
                        modelVersion += 1
                        break
                    else:
                        print(' Mergers rejected. \n')

            sm_merged.append(sm)
            if fnSaveIntermediate is not None:
                saveCheckpoint(ngStart, ngFinal, S0, P0, SnumVis0,
                                     pv0, PBs0, PbT0,
                                     sm_markov, sm_merged, sm_deleted, fnSaveIntermediate, mergeStep=pValueStep)
        pv, PBs, PbT = pv0, PBs0, PbT0
        S = S0.copy()
        P = P0.copy()
        SnumVis = SnumVis0.copy()

        print(f'\nAfter sequence-prob based merging, pv= {pv:.3f}, Pb sampled range=('
              f'{PBs.min():.3f}, {PBs.max():.3f}) seq Pb= {PbT:.3f}')
        print(f'S={S}\n')
        if fnSaveIntermediate is not None:
            # Checkpoint only; no stray sm_merged.append(sm) of a leaked loop variable.
            saveCheckpoint(
                ngStart, ngFinal, S, P, SnumVis, pv, PBs, PbT,
                sm_markov, sm_merged, sm_deleted, fnSaveIntermediate, mergeStep=pValueStep,
                pairwise_complete=pairwise_complete
            )

        ###
        # (4) Pairwise merging
        ###

        # A sweep walks the symbols one at a time. Every pair of the symbol is
        # scored against the model frozen at the start of that symbol, the best
        # acceptable pair is merged, and the next symbol is then swept against the
        # model that merge produced. So a symbol sees the merges committed earlier
        # in the same sweep instead of a model frozen for the whole pass, and no
        # cross-symbol batch has to be tested jointly. Sweeps repeat until a full
        # pass over the symbols commits nothing. The winner is committed on the
        # measurement its sweep already made, so no symbol costs a confirming
        # sampling run.
        #
        # Measured pair p-values are checkpointed periodically, keyed by a
        # fingerprint of the model they were measured on. An interrupted run
        # therefore resumes mid-sweep instead of re-sampling pairs it already
        # tested. This matters most for the sweep that ends the stage: it scores
        # every pair, commits nothing, and so runs against a single unchanging
        # model, which keeps every one of its measurements valid on resume.
        #
        # With refitAfterMerge every pair of the symbol is first merged and
        # refitted, which is much cheaper than sampling. The pairs are then sampled
        # from the most to the least likely, and the first acceptable one is
        # merged. A symbol without an acceptable pair still has all pairs sampled.
        pairCap = (STAGE4_FIRST_PASS_CAPS.get(stage4FirstPass)
                   if pValueStep == firstThreshold else None)
        if stage4FirstPass:
            print(f"Stage 4 {stage4FirstPass} threshold={pValue_intermediate:.4f} "
                  f"pair cap={min(nSample, pairCap or nSample)}")
        if pairwise_complete:
            print('\nPairwise merging already completed. Skipping.')
        else:
            print('\nTesting all same-symbol state pairs...')
            if sparseStage4:
                P = sparse.csr_matrix(P, dtype=np.float64)

        # Reuse refit workers across symbols and sweeps at this threshold.
        # map preserves input order for tied likelihoods.
        with ThreadPoolExecutor(max_workers=refitWorkers) as refitPool:
            pairwise_sweep = 0
            resting = set()
            pairwise_pv_cache = _emptyPairwisePvCache()
            if pairwise_pvs:
                restored = _loadPairwisePvCache(pairwise_pvs, S, P, refitTag)
                if restored:
                    pairwise_pv_cache = {
                        'model': _modelFingerprint(S, P, refitTag),
                        'pvs': restored
                    }

            def checkpoint_pairwise_pvs():
                """Persist the current model together with its scored pairs."""
                if fnSaveIntermediate is None:
                    return
                saveCheckpoint(
                    ngStart, ngFinal, S, P, SnumVis, pv, PBs, PbT,
                    sm_markov, sm_merged, sm_deleted, fnSaveIntermediate, mergeStep=pValueStep,
                    pairwise_complete=False, pairwise_pvs=pairwise_pv_cache
                )

            while not pairwise_complete:
                pairwise_sweep += 1
                print(f'\nPairwise merging sweep {pairwise_sweep}')

                if str(samplingBackend).lower() != "c":
                    raise ValueError("C-only build: only samplingBackend='c' is supported")

                n_pairs_tested = 0
                n_pairs_reused = 0
                n_merges_committed = 0
                n_rested = 0

                def evaluate(candidates, states):
                    nonlocal n_pairs_tested
                    for result in _evaluatePairwiseCandidatesC(
                            candidates, states, osIn, nSample, samplingSeed=samplingSeed,
                            sequenceBackend=sequenceBackend, sequenceDevice=sequenceDevice,
                            nullSampler=nullSampler, threshold=pValue_intermediate,
                            observations=packedObservations, stage4Schedule=stage4Schedule,
                            pairCap=pairCap,
                            confirmBelow=history.cutoff if history else 0.):
                        n_pairs_tested += 1
                        if history:
                            history.record(result, pairError if len(result['PBs']) < nSample
                                           else earlyDecisionError)
                        status = 'candidate' if result['pv'] >= pValue_intermediate else 'rejected'
                        print(f" Pair ({result['ii']}, {result['jj']}) "
                              f"sym {result['sm']}: pv={result['pv']:.4f} "
                              f"(need >= {pValue_intermediate:.4f}) [{status}]")
                        # The final priority queue can reject many pairs between
                        # commits. Save the updated history only after a rejection.
                        if priorityPass and result['pv'] < pValue_intermediate:
                            checkpoint_pairwise_pvs()
                        yield result

                if priorityPass:
                    accepted = _priorityMerge(
                        S, P, SnumVis, symU, history, pValue_intermediate,
                        packedSeqs, Pcut, bwPTol, stage4MaxSteps, refitPool, evaluate)
                    if accepted:
                        winner = accepted['candidate']
                        history.advance(winner['retained'], [(winner['ii'], winner['jj'])])
                        S, P, SnumVis = accepted['S'], accepted['P'], accepted['SnumVis']
                        pv, PBs, PbT = accepted['pv'], accepted['PBs'], accepted['PbT']
                        pairwise_pv_cache = _emptyPairwisePvCache()
                        checkpoint_pairwise_pvs()
                        continue

                for sm in (() if priorityPass else symU):
                    if sm in resting:
                        n_rested += 1
                        continue
                    # Freeze per symbol, not per sweep: this symbol is scored
                    # against the model the previous symbol's merge produced.
                    frozenS = S.copy()
                    frozenP = P if sparseStage4 else P.copy()
                    frozenSnumVis = SnumVis.copy()

                    # Pairs already scored against this exact model, whether
                    # earlier in this sweep or in an interrupted run.
                    # Every commit invalidates the cache. H2 hashes it at save time.
                    scored = pairwise_pv_cache['pvs']

                    symbol_results = []

                    def unscored(candidates, sm=sm, scored=scored,
                                 sink=symbol_results):
                        """Serve cached pairs directly; sample only the rest."""
                        nonlocal n_pairs_reused
                        for cand in candidates:
                            key = (int(cand['ii']), int(cand['jj']))
                            if key in scored:
                                # Sampling this pair again on the same model would
                                # only reproduce the stored pv. PBs/PbT are not
                                # cached, so a winner from here is replayed once.
                                print(
                                    f" Pair {key} sym {sm}: pv="
                                    f"{scored[key]:.4f} [from checkpoint]"
                                )
                                stored = type(cand)(cand if refitAfterMerge else {})
                                stored.update({
                                    'ii': key[0], 'jj': key[1], 'sm': sm,
                                    'pv': scored[key], 'PBs': None, 'PbT': None,
                                })
                                sink.append(stored)
                                n_pairs_reused += 1
                                continue
                            yield cand

                    if refitAfterMerge:
                        eligible = history.pairs(frozenS, sm, pValue_intermediate) if history else None
                        refitted = _refitPairwiseCandidates(
                            frozenS, frozenP, frozenSnumVis, sm, packedSeqs, Pcut,
                            pTol=bwPTol, maxSteps=stage4MaxSteps, pool=refitPool, pairs=eligible,
                        )

                        def untilAccepted(cands, scored=scored):
                            """Stop at the first pair known to be acceptable."""
                            for cand in cands:
                                yield cand
                                key = (int(cand['ii']), int(cand['jj']))
                                if scored.get(key, -1.0) >= pValue_intermediate:
                                    return

                        pairCandidates = untilAccepted(refitted)
                    elif pairSelectionSize:
                        order = _pooledLikelihoodOrder(
                            frozenS, frozenP, frozenSnumVis, sm, Pcut, packedSeqs, refitPool)
                        pairCandidates = _selectivePairs(
                            frozenS, frozenP, frozenSnumVis, sm, Pcut, order,
                            pairSelectionSize, scored, pValue_intermediate)
                    else:
                        pairCandidates = _iterFrozenPairwiseCandidates(
                            frozenS, frozenP, frozenSnumVis, [sm], Pcut
                        )

                    for result in evaluate(unscored(pairCandidates), frozenS):
                        symbol_results.append(result)
                        # Include the measurement if a checkpoint is due.
                        _recordPairwisePvs([result], scored)
                        checkpoint_pairwise_pvs()

                    ranked = _rankAcceptablePairwiseCandidates(
                        symbol_results, pValue_intermediate
                    )
                    if not ranked:
                        print(f' Symbol {sm}: no acceptable pair.')
                        if refitAfterMerge and _PAIR_REST:
                            resting.add(sm)
                        continue

                    def replay_winner(cand, frozenS=frozenS, frozenP=frozenP,
                                      frozenSnumVis=frozenSnumVis):
                        """Recover the winner's null from the frozen model.

                        Reached for a pair whose pv came from the checkpoint,
                        which carries no sampled null. The seed and the model are
                        unchanged, so this reproduces the pv it replaces.
                        """
                        if cand.get('refitted'):
                            PReplay = cand['P']
                        else:
                            _, PTestRaw = _mergeStateJJtoII(
                                int(cand['ii']), int(cand['jj']), len(frozenS),
                                frozenSnumVis, frozenP
                            )
                            PReplay = normP(PTestRaw, Pcut=Pcut)
                        return samplePV(
                            frozenS, PReplay, osIn, pooledPair=not refitAfterMerge,
                            nSample=nSample, stage4Schedule=stage4Schedule, pairCap=pairCap,
                            confirmBelow=history.cutoff if history else 0.,
                            samplingBackend=samplingBackend,
                            samplingDevice=samplingDevice,
                            samplingSeed=samplingSeed,
                            samplingBatchSize=samplingBatchSize,
                            sequenceBackend=sequenceBackend,
                            sequenceDevice=sequenceDevice,
                        )

                    accepted = _commitBestPairwiseMerge(
                        frozenS, frozenP, frozenSnumVis, ranked, Pcut,
                        replay=replay_winner,
                    )

                    S = accepted['S']
                    P = accepted['P']
                    SnumVis = accepted['SnumVis']
                    pv = accepted['pv']
                    PBs = accepted['PBs']
                    PbT = accepted['PbT']
                    n_merges_committed += 1
                    winner = accepted['candidate']
                    if history:
                        history.advance(winner['retained'], [(winner['ii'], winner['jj'])])
                    print(
                        f" Symbol {sm}: merged ({winner['ii']}, "
                        f"{winner['jj']}). S={S}; len(S)={len(S)}"
                    )

                    # The model moved on, so every scored pair is stale: state
                    # indices shifted and no later frozen model can equal an
                    # earlier one. Drop the cache and checkpoint the new model.
                    pairwise_pv_cache = _emptyPairwisePvCache()
                    checkpoint_pairwise_pvs()

                    if not refitAfterMerge or _PAIR_MISSES <= 0:
                        continue
                    # Go on down the same ranking. Each further pair is merged
                    # and refitted on the current model just before its test,
                    # so only the order in which pairs are tried is older.
                    where = {}

                    def follow(cand, where=where):
                        """Track where the states of this symbol went."""
                        kept = cand['retained']
                        new = {old: pos for pos, old in enumerate(kept)}
                        for k in list(where):
                            at = cand['ii'] if where[k] == cand['jj'] else where[k]
                            if at in new:
                                where[k] = new[at]
                            else:
                                del where[k]

                    for k in np.where(np.asarray(frozenS) == sm)[0]:
                        where[int(k)] = int(k)
                    follow(winner)
                    failed = {(r['ii'], r['jj']) for r in symbol_results
                              if r['pv'] < pValue_intermediate}
                    waiting = [(c['ii'], c['jj']) for c in refitted
                               if (c['ii'], c['jj']) not in failed]
                    del refitted, pairCandidates
                    misses = 0
                    while waiting and misses < _PAIR_MISSES:
                        batch = {}
                        while waiting and len(batch) < REFIT_BATCH_SIZE:
                            a, b = waiting.pop(0)
                            if a not in where or b not in where:
                                continue
                            now = tuple(sorted((where[a], where[b])))
                            if now[0] != now[1] and now not in batch:
                                if history and not history.eligible(*now, pValue_intermediate):
                                    continue
                                batch[now] = (a, b)
                        if not batch:
                            break
                        further = _refitPairwiseCandidates(
                            S, P, SnumVis, sm, packedSeqs, Pcut, pTol=bwPTol,
                            maxSteps=stage4MaxSteps, pairs=list(batch), pool=refitPool)
                        # Test them from the most to the least likely; those after
                        # the first acceptable pair wait for the next batch.
                        best = None
                        tested = set()
                        for result in evaluate(further, S):
                            tested.add((result['ii'], result['jj']))
                            if result['pv'] >= pValue_intermediate:
                                best = result
                                break
                            misses += 1
                            if misses >= _PAIR_MISSES:
                                break
                        if best is None:
                            continue
                        misses = 0
                        waiting = [batch[(c['ii'], c['jj'])] for c in further
                                   if (c['ii'], c['jj']) not in tested] + waiting
                        SBefore = S.copy()
                        accepted = _commitBestPairwiseMerge(
                            S, P, SnumVis, [best], Pcut,
                            replay=lambda c, s=SBefore, p=P, v=SnumVis:
                                replay_winner(c, s, p, v))
                        S, P = accepted['S'], accepted['P']
                        SnumVis = accepted['SnumVis']
                        pv, PBs, PbT = (accepted['pv'], accepted['PBs'],
                                        accepted['PbT'])
                        n_merges_committed += 1
                        follow(best)
                        if history:
                            history.advance(best['retained'], [(best['ii'], best['jj'])])
                        print(f" Symbol {sm}: merged ({best['ii']}, "
                              f"{best['jj']}). len(S)={len(S)}")
                        checkpoint_pairwise_pvs()

                # A reused pv is a pair that exists but cost nothing this run, so
                # the sweep is empty only when nothing was seen at all.
                n_pairs_seen = n_pairs_tested + n_pairs_reused

                if n_merges_committed == 0 and n_rested > 0:
                    # Only a sweep over all symbols without a merge ends the stage.
                    print(f' No merge; trying the {n_rested} rested symbol(s) again.')
                    resting.clear()
                    continue

                if n_pairs_seen == 0:
                    pairwise_complete = True
                    print(' No same-symbol pairs remain. Pairwise merging is complete.')
                    break

                if n_merges_committed == 0:
                    pairwise_complete = True
                    print(f' No acceptable pair after testing {n_pairs_seen} '
                          f'pairs. Pairwise merging is complete.')
                    break

                print(
                    f' Sweep {pairwise_sweep} committed {n_merges_committed} '
                    f'merge(s) over {n_pairs_seen} pair(s) '
                    f'({n_pairs_tested} sampled, {n_pairs_reused} from '
                    f'checkpoint). S={S}; len(S)={len(S)}'
                )

        if sparseStage4 and sparse.issparse(P):
            P = P.toarray()
        if not lastStep:
            print(f'Merging step pv >= {pValue_intermediate:.4f} done: '
                  f'pv={pv:.4f}, len(S)={len(S)}')
            sm_markov, sm_merged, sm_deleted = [], [], []
            pairwise_complete, pairwise_pvs = False, None
        elif fnSaveIntermediate is not None:
            saveCheckpoint(ngStart, ngFinal, S, P, SnumVis, pv, PBs, PbT,
                           sm_markov, sm_merged, sm_deleted, fnSaveIntermediate,
                           mergeStep=pValueStep, pairwise_complete=True, force=True)

    # final model.
    # Every merge was accepted on the same random numbers (samplingSeed), at
    # pValue_intermediate. That favours merges that happen to do well on those
    # samples, so the finished model is judged at pValue on fresh samples.
    pvMerging = pv
    finalSeed = (samplingSeed + 0x9E3779B9) & 0xFFFFFFFF
    pv, PBs, PbT = samplePV(
        S, P, osIn, nSample=nSample, samplingBackend=samplingBackend,
        samplingDevice=samplingDevice, samplingSeed=finalSeed,
        samplingBatchSize=samplingBatchSize,
        sequenceBackend=sequenceBackend, sequenceDevice=sequenceDevice,
        final=True,
    )
    print(f'Found model S={S}')
    print(f'pv={pv:.4f} on fresh samples (pv={pvMerging:.4f} during merging)')
    if pv >= pValue:
        print(f'Final model accepted: pv >= {pValue}')
    else:
        print(f'WARNING: final model rejected: pv < {pValue}')

    if fnSave is not None:
        saveNGramPOMMSearchRes(S, P, ng, pv, PbT, SnumVis, fnSave)
        print(f'Removing the intermediate data file {fnSaveIntermediate}')
        os.remove(fnSaveIntermediate)

    return S, P, pv, PBs, PbT
    
def MinPOMMSimpDeleteStates(S, osIn, nRerun=50, pValue=pValue, nSample=nSamples,
                            fnSaveIntermediate=None, samplingBackend="auto",
                            samplingDevice=None, samplingSeed=None,
                            samplingBatchSize=None, sequenceBackend="auto",
                            sequenceDevice=None, bwBackend="auto", bwDevice=None,
                            bwSeed=None, bwMaxSteps=10000, bwPTol=1e-6,
                            bwIterationsPerDispatch=50,
                            bwMemoryBudgetBytes=None):
    """
    Simplify by deleting states while keeping the model statistically
    acceptable (p-value of the observed sequences stays above pValue).

    Input parameters:
        S     - initial POMM state vector (ignored if resuming from an
                intermediate file: the file's state is authoritative)
        osIn  - observed sequences
        nRerun - number of times B-W is run with different seeds
        nSample - number of sampled sequence sets for the p-value test
        fnSaveIntermediate - checkpoint file written by NGramPOMMSearch;
                if given, state is loaded from it and progress is saved
                back to it after every accepted deletion and every
                completed symbol

    Returns
        [S, P, pv, PBs, PbT, Pc] on success
        None if no intermediate file was given and no deletion was accepted
        (Pc is None unless at least one deletion was accepted in THIS call,
        since Pc comes from the accepting B-W run)
    """

    (samplingBackend, samplingDevice, sequenceBackend, sequenceDevice,
     bwBackend, bwDevice) = _resolvePOMMBackends(
        samplingBackend, samplingDevice, sequenceBackend, sequenceDevice,
        bwBackend, bwDevice
    )

    print('\nTest deleting states...\n')

    resumed = fnSaveIntermediate is not None
    Pc = None
    flag = 0

    if resumed:
        # The caller checkpoints the full state immediately before calling,
        # so the file always reflects the current model -- including any
        # deletions accepted in a previous, interrupted run of this stage.
        (ngStart, ngFinal, S, P, SnumVis, pv, PBs, PbT,
         sm_markov, sm_merged, sm_deleted,
         pairwise_complete,
         pairwise_pvs) = readIntermediateData(fnSaveIntermediate)
    else:
        sm_deleted = []
        SnumVis = None
        # P, pv, PBs, PbT stay undefined until the first accepted deletion;
        # they are only returned when flag == 1, which guarantees they exist.

    syms = list(np.unique(S[2:]))

    for sm in syms:

        if sm in sm_deleted:
            print(f'    sym {sm} already tested. Skipping.')
            continue

        while True:
            iid = [ii for ii in range(len(S)) if S[ii] == sm]
            if len(iid) <= 1:
                break

            kk = iid[0]
            STest = S.copy()
            STest = STest[:kk] + STest[kk + 1:]
            print('\nTest removing state', kk, 'with sym', S[kk])

            PTest, ml, PcTest, stdml, ML = BWPOMMCParallel(
                STest, osIn, nRerun=nRerun, bwBackend=bwBackend,
                bwDevice=bwDevice, bwSeed=bwSeed, maxSteps=bwMaxSteps,
                pTol=bwPTol,
                bwIterationsPerDispatch=bwIterationsPerDispatch,
                bwMemoryBudgetBytes=bwMemoryBudgetBytes
            )
            pvTest, PBsTest, PbTTest = getPVSampledSeqsPOMM(
                STest, PTest, osIn, nSample=nSample,
                samplingBackend=samplingBackend, samplingDevice=samplingDevice,
                samplingSeed=samplingSeed, samplingBatchSize=samplingBatchSize,
                sequenceBackend=sequenceBackend, sequenceDevice=sequenceDevice
            )

            if pvTest >= pValue:
                S = STest.copy()
                P = PTest.copy()
                pv = pvTest
                PBs = PBsTest
                PbT = PbTTest
                Pc = PcTest
                if SnumVis is not None:
                    SnumVis = SnumVis[:kk] + SnumVis[kk + 1:]
                print(' Deletion accepted. pv=', pv, ' S=', S, ' len(S)=', len(S))
                flag = 1

                # Checkpoint after EVERY accepted deletion, not only per
                # symbol: each B-W run is expensive, and an interruption
                # between acceptances would otherwise lose the new model.
                if resumed:
                    saveIntermediateData(
                        ngStart, ngFinal, S, P, SnumVis, pv, PBs, PbT,
                        sm_markov, sm_merged, sm_deleted, fnSaveIntermediate,
                        pairwise_complete=pairwise_complete
                    )
            else:
                print(f' Rejected deletion. pv={pvTest:.4f}')
                break   # no need for further deletion tests on this symbol

        sm_deleted.append(sm)
        if resumed:
            saveIntermediateData(
                ngStart, ngFinal, S, P, SnumVis, pv, PBs, PbT,
                sm_markov, sm_merged, sm_deleted, fnSaveIntermediate,
                pairwise_complete=pairwise_complete
            )

    if resumed:
        # The loaded state is authoritative even if no NEW deletion was
        # accepted in this call: deletions accepted in a previous interrupted
        # run are already folded into S, P, pv, PBs, PbT read from the file.
        # Returning None here would silently discard them in the caller.
        print('\nState after deletion stage S = ', S)
        print(f'    After deleting states model pv= {pv}')
        return [S, P, pv, PBs, PbT, Pc]

    if flag == 1:
        print('\nUpdated state S = ', S)
        print(f'    After deleting states model pv= {pv}')
        return [S, P, pv, PBs, PbT, Pc]
    else:
        print('\nNo updates')
        return None    
    


# compute the most likely path of the state given the sequence
# This is the Viterbi algorithm. 
# Input:
#   S - state vector
#   P - transition probabilities
#   seq - sequence
# Return:
#   stateSeq - the most probable state sequence
#   prob - probability of the most probable sequence
def computeMostProbableStateSequence(S,P,seq):
    sseq = [0]+seq+[-1]
    N = len(S)
    T = len(sseq)
    
    PS = np.zeros((N,T))                   # probability of the the state sequence at state i time step t. 
    SS = np.zeros((N,T)).astype('int')     # the state selected for time t for state i. 
    PS[0,0] = 1         # starting from the start state 
    
    # forward pass
    for t in range(1,T):
        for jj in range(N):
            if S[jj] != sseq[t]:    # the state does not have the right symbol at this time point. 
                continue    
            imax = np.argmax(PS[:,t-1] * P[:,jj])
            SS[jj,t] = imax
            PS[jj,t] = PS[imax,t-1] * P[imax,jj]
        
    prob = PS[1,T-1]                # this is the maximum probability. 
    stateSeq = [SS[1,T-1]]      # this is the last state before the end state
    for t in range(T-2,1,-1):   # trace back.
        imax = stateSeq[0]
        stateSeq = [SS[imax,t]]+stateSeq
    return stateSeq, prob   
    

lib.computeSeqProbPOMM_CSR.argtypes = [
    ctypes.c_int,                         # N
    ctypes.POINTER(ctypes.c_int),         # S
    ctypes.POINTER(ctypes.c_int),         # row_ptr
    ctypes.POINTER(ctypes.c_int),         # col_ind
    ctypes.POINTER(ctypes.c_double),      # Pval
    ctypes.c_int,                         # ns
    ctypes.POINTER(ctypes.c_int),         # seq
]

lib.computeSeqProbPOMM_CSR.restype = ctypes.c_double

def computeSeqProbPOMMC(N, S, P, seq, PU, ii, Pcut=0.0):
    """
    Compute probability of a single sequence using CSR C function.

    Original dense P is converted to CSR before calling C.
    """

    S = np.asarray(S, dtype=np.int32)
    seq = np.asarray([0] + list(seq) + [-1], dtype=np.int32)
    nSeq = len(seq)
    
    P_csr = sparse.csr_matrix(P, dtype=np.float64)
    # Clean CSR representation
    P_csr.sum_duplicates()
    P_csr.eliminate_zeros()
    P_csr.sort_indices()

    rowPtr = np.ascontiguousarray(P_csr.indptr, dtype=np.int32)
    colInd = np.ascontiguousarray(P_csr.indices, dtype=np.int32)
    val = np.ascontiguousarray(P_csr.data, dtype=np.float64)
    
    prob = lib.computeSeqProbPOMM_CSR(
        ctypes.c_int(N),
        S.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        rowPtr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        colInd.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        val.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int(nSeq),
        seq.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
    )

    PU[ii] = prob
    return prob

def computeSeqProbPOMMC_CSR_arrays(N, S, rowPtr, colInd, val, seq, PU=None, ii=None):
    seq = np.asarray([0] + list(seq) + [-1], dtype=np.int32)
    nSeq = len(seq)

    prob = lib.computeSeqProbPOMM_CSR(
        ctypes.c_int(N),
        S.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        rowPtr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        colInd.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        val.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int(nSeq),
        seq.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
    )

    if PU is not None and ii is not None:
        PU[ii] = prob

    return prob    

# compute the modified sequence completeness
def computeModifiedSequenceCompleteness(
    S, P, osT, *, sequenceBackend="c", sequenceDevice=None
):
    print(' Getting unique sequences...')
    osU, osK, symU = getUniqueSequences(osT)

    N = len(S)
    S = np.ascontiguousarray(S, dtype=np.int32)
    print(' Computing PU...')

    if sequenceBackend.lower() == "c":
        print(' Preparing CSR P...')
        P_csr = sparse.csr_matrix(P, dtype=np.float64)
        P_csr.sum_duplicates()
        P_csr.eliminate_zeros()
        P_csr.sort_indices()

        rowPtr = np.ascontiguousarray(P_csr.indptr, dtype=np.int32)
        colInd = np.ascontiguousarray(P_csr.indices, dtype=np.int32)
        val = np.ascontiguousarray(P_csr.data, dtype=np.float64)
        assert rowPtr.shape[0] == N + 1
        assert colInd.shape[0] == val.shape[0]

        def worker(item):
            i, seq = item
            prob = computeSeqProbPOMMC_CSR_arrays(
                N, S, rowPtr, colInd, val, seq, None, None
            )
            return i, prob

        PU = np.zeros(len(osU), dtype=np.float64)
        with ThreadPoolExecutor(max_workers=nProc) as executor:
            for i, prob in executor.map(worker, enumerate(osU)):
                PU[i] = prob
    else:
        raise ValueError("C-only build: only sequenceBackend='c' is supported")

    print(' Done.')

    Pc = np.sum(PU)

    if Pc < 1e-5:
        return 0.0

    osK = np.asarray(osK, dtype=np.float64)
    PP = osK / np.sum(osK)

    PU = PU / Pc
    dd = 0.5 * np.sum(np.abs(PU - PP))

    Pb = (
        (1 - betaTotalVariationDistance) * Pc
        + betaTotalVariationDistance * (1 - dd)
    )

    return Pb

    
# get the distributions of modified sequence completeness given the model and number of sequences
# helper function for pool. 
def getModifiedSequenceCompletenessSamplingModel(params):
    S,P,N,nSample = params
    PBs = []
    for ii in range(nSample):
        osT = generateSequencePOMM(S,P,N)
        Pb = computeModifiedSequenceCompleteness(S,P,osT)
        PBs.append(Pb)
    return PBs


lib.getModifiedSequenceCompletenessSamplingModelCSR_C.argtypes = [
    ctypes.c_int,                          # nSeqs
    ctypes.c_int,                          # N
    ctypes.POINTER(ctypes.c_int),          # S
    ctypes.c_int,                          # nnz
    ctypes.POINTER(ctypes.c_int),          # rowPtr
    ctypes.POINTER(ctypes.c_int),          # colInd
    ctypes.POINTER(ctypes.c_double),       # val
    ctypes.c_int,                          # nSample
    ctypes.POINTER(ctypes.c_double),       # PBs
    ctypes.c_double,                       # beta
    ctypes.c_int,                          # randSeed
]
lib.getModifiedSequenceCompletenessSamplingModelCSR_C.restype = None


class CSRMatrixC(ctypes.Structure):
    _fields_ = [
        ("N", ctypes.c_int),
        ("nnz", ctypes.c_int),
        ("rowPtr", ctypes.POINTER(ctypes.c_int)),
        ("colInd", ctypes.POINTER(ctypes.c_int)),
        ("val", ctypes.POINTER(ctypes.c_double)),
    ]


lib.getUniqueSeqProbsPOMM_CSR.argtypes = [
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(CSRMatrixC),
]
lib.getUniqueSeqProbsPOMM_CSR.restype = ctypes.POINTER(ctypes.c_double)
lib.freeArray.argtypes = [ctypes.POINTER(ctypes.c_double)]
lib.freeArray.restype = None

# Reentrant, enumeration-free sampler: takes pre-enumerated unique-sequence
# probabilities so enumeration happens once, and uses a per-call RNG state so it
# is safe to run concurrently on threads.
lib.sampleModifiedCompletenessFromProbs_C.argtypes = [
    ctypes.POINTER(ctypes.c_double),  # pU (length nU)
    ctypes.c_int,                     # nU
    ctypes.c_int,                     # nSeqs
    ctypes.c_int,                     # nSample
    ctypes.c_double,                  # beta
    ctypes.c_uint,                    # seed
    ctypes.POINTER(ctypes.c_double),  # PBs out (length nSample)
]
lib.sampleModifiedCompletenessFromProbs_C.restype = None

# Build the alias table once (parallel arrays) and share it read-only across
# sampling threads, so the O(nU) table build isn't repeated per thread.
lib.buildAliasTableArrays_C.argtypes = [
    ctypes.POINTER(ctypes.c_double),  # pU
    ctypes.c_int,                     # nU
    ctypes.POINTER(ctypes.c_int),     # aliasOut
    ctypes.POINTER(ctypes.c_double),  # probOut
]
lib.buildAliasTableArrays_C.restype = None

lib.sampleFromAliasArrays_C.argtypes = [
    ctypes.POINTER(ctypes.c_int),     # alias (shared)
    ctypes.POINTER(ctypes.c_double),  # prob (shared)
    ctypes.POINTER(ctypes.c_double),  # pU (shared)
    ctypes.c_int,                     # nU
    ctypes.c_int,                     # nSeqs
    ctypes.c_int,                     # nSample
    ctypes.c_double,                  # beta
    ctypes.c_uint,                    # seed
    ctypes.POINTER(ctypes.c_double),  # PBs out
]
lib.sampleFromAliasArrays_C.restype = None


def getUniqueSequenceProbabilitiesPOMMC(S, P):
    """Enumerate model-sequence probabilities once for a sampling backend."""
    S = np.ascontiguousarray(S, dtype=np.int32)
    N = len(S)
    P = np.asarray(P, dtype=np.float64).reshape((N, N))
    P_csr = sparse.csr_matrix(P, dtype=np.float64)
    P_csr.sum_duplicates()
    P_csr.eliminate_zeros()
    P_csr.sort_indices()

    rowPtr = np.ascontiguousarray(P_csr.indptr, dtype=np.int32)
    colInd = np.ascontiguousarray(P_csr.indices, dtype=np.int32)
    val = np.ascontiguousarray(P_csr.data, dtype=np.float64)
    matrix = CSRMatrixC(
        N,
        int(P_csr.nnz),
        rowPtr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        colInd.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        val.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )

    result_ptr = lib.getUniqueSeqProbsPOMM_CSR(
        ctypes.c_int(N),
        S.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ctypes.byref(matrix),
    )
    if not result_ptr:
        raise MemoryError("C sequence-probability enumeration failed")

    try:
        n_unique = int(result_ptr[0])
        if n_unique <= 0:
            raise ValueError("the model has no enumerable terminal sequences")
        probabilities = np.ctypeslib.as_array(
            result_ptr, shape=(n_unique + 1,)
        )[1:].copy()
    finally:
        lib.freeArray(result_ptr)

    probabilities = np.asarray(probabilities, dtype=np.float32)
    probabilities /= probabilities.sum(dtype=np.float32)
    return probabilities


def _enumerateSeqProbsRawC(S, P):
    """Enumerate the raw (un-normalized) unique terminal-sequence probabilities.

    Same C enumeration as getUniqueSequenceProbabilitiesPOMMC, but returns the
    raw float64 probabilities (seqP[1..nU]) exactly as the legacy C sampler used
    them internally -- so sampling from these reproduces the old statistic.
    """
    S = np.ascontiguousarray(S, dtype=np.int32)
    N = len(S)
    P = np.asarray(P, dtype=np.float64).reshape((N, N))
    P_csr = sparse.csr_matrix(P, dtype=np.float64)
    P_csr.sum_duplicates()
    P_csr.eliminate_zeros()
    P_csr.sort_indices()

    rowPtr = np.ascontiguousarray(P_csr.indptr, dtype=np.int32)
    colInd = np.ascontiguousarray(P_csr.indices, dtype=np.int32)
    val = np.ascontiguousarray(P_csr.data, dtype=np.float64)
    matrix = CSRMatrixC(
        N,
        int(P_csr.nnz),
        rowPtr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        colInd.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        val.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )

    result_ptr = lib.getUniqueSeqProbsPOMM_CSR(
        ctypes.c_int(N),
        S.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ctypes.byref(matrix),
    )
    if not result_ptr:
        raise MemoryError("C sequence-probability enumeration failed")
    try:
        n_unique = int(result_ptr[0])
        if n_unique <= 0:
            raise ValueError("the model has no enumerable terminal sequences")
        pU = np.ctypeslib.as_array(result_ptr, shape=(n_unique + 1,))[1:].copy()
    finally:
        lib.freeArray(result_ptr)
    return np.ascontiguousarray(pU, dtype=np.float64)


def _cSamplingWorkerCount(nSample):
    """Return a bounded number of native sampling threads."""
    if nSample <= 0:
        return 1

    setting = "POMM_SAMPLING_THREADS"
    configured = os.environ.get(setting)
    if configured is None:
        # Preserve compatibility with the former multiprocessing setting.
        setting = "POMM_SAMPLING_PROCESSES"
        configured = os.environ.get(setting)

    if configured is None:
        limit = 8
    else:
        try:
            limit = int(configured)
        except ValueError as exc:
            raise ValueError(f"{setting} must be an integer") from exc
        if limit <= 0:
            raise ValueError(f"{setting} must be positive")

    return max(1, min(nProc, int(nSample), limit))


def _sampleModifiedCompletenessThreaded(
    S, P, nSeqs, nSample, samplingSeed=None, workerCount=None
):
    """Pure-C Pb-null sampler: enumerate once, then sample across threads.

    Replaces the multiprocessing.Pool approach (which re-enumerated in every
    worker and paid process-spawn/pickle overhead).  The C sampler releases the
    GIL and uses a per-call RNG state, so the shared read-only pU is sampled in
    true parallel with no re-enumeration and no interpreter re-import.
    """
    if nSeqs <= 0:
        raise ValueError("nSeqs must be positive")
    if nSample < 0:
        raise ValueError("nSample must be nonnegative")
    if nSample == 0:
        return np.empty(0, dtype=np.float64)

    if workerCount is None:
        nWorkers = _cSamplingWorkerCount(nSample)
    else:
        nWorkers = int(workerCount)
        if nWorkers <= 0:
            raise ValueError("workerCount must be positive")
        nWorkers = min(nWorkers, int(nSample))

    pU = _enumerateSeqProbsRawC(S, P)                 # ONE enumeration
    nU = len(pU)
    pU_ptr = pU.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    # Build the alias table ONCE; threads share these two read-only arrays.
    alias = np.empty(nU, dtype=np.int32)
    prob = np.empty(nU, dtype=np.float64)
    lib.buildAliasTableArrays_C(
        pU_ptr, nU,
        alias.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        prob.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    alias_ptr = alias.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
    prob_ptr = prob.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    NS = computeNumTasksProc(nSample, nWorkers)       # per-thread sample counts
    workerSeeds = _cSamplingWorkerSeeds(nWorkers, samplingSeed)
    outs = [np.empty(int(NS[k]), dtype=np.float64) for k in range(nWorkers)]
    beta = ctypes.c_double(betaTotalVariationDistance)

    def worker(k):
        if NS[k] <= 0:
            return
        lib.sampleFromAliasArrays_C(
            alias_ptr, prob_ptr, pU_ptr, nU, int(nSeqs), int(NS[k]), beta,
            ctypes.c_uint(workerSeeds[k] & 0xFFFFFFFF),
            outs[k].ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )

    with ThreadPoolExecutor(max_workers=nWorkers) as ex:
        list(ex.map(worker, range(nWorkers)))

    return np.concatenate([o for o in outs if o.size])


def _cSamplingWorkerSeeds(nWorkers, samplingSeed=None):
    """Create independent C RNG seeds, deterministically when requested."""
    if nWorkers < 0:
        raise ValueError("nWorkers must be nonnegative")

    seedSequence = np.random.SeedSequence(samplingSeed)
    workerSequences = seedSequence.spawn(nWorkers)
    return [
        int(sequence.generate_state(1, dtype=np.uint32)[0] & np.uint32(0x7fffffff))
        for sequence in workerSequences
    ]


def getModifiedSequenceCompletenessSamplingModelC(params):
    S, P, nSeq, nSample, randSeed = params

    # State-symbol vector
    S = np.ascontiguousarray(S, dtype=np.int32)
    N = len(S)

    # Dense input P -> CSR
    P = np.asarray(P, dtype=np.float64)

    assert P.size == N * N, f"P.size={P.size}, expected {N*N}"
    P = P.reshape((N, N))

    P_csr = sparse.csr_matrix(P, dtype=np.float64)

    # Clean CSR representation
    P_csr.sum_duplicates()
    P_csr.eliminate_zeros()
    P_csr.sort_indices()

    rowPtr = np.ascontiguousarray(P_csr.indptr, dtype=np.int32)
    colInd = np.ascontiguousarray(P_csr.indices, dtype=np.int32)
    val = np.ascontiguousarray(P_csr.data, dtype=np.float64)

    nnz = int(P_csr.nnz)

    assert ctypes.sizeof(ctypes.c_int) == S.dtype.itemsize
    assert ctypes.sizeof(ctypes.c_int) == rowPtr.dtype.itemsize
    assert ctypes.sizeof(ctypes.c_int) == colInd.dtype.itemsize

    assert rowPtr.size == N + 1
    assert colInd.size == nnz
    assert val.size == nnz
    assert nSeq >= 0
    assert nSample >= 0

    PBs = np.zeros(nSample, dtype=np.float64)

    lib.getModifiedSequenceCompletenessSamplingModelCSR_C(
        ctypes.c_int(nSeq),
        ctypes.c_int(N),
        S.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ctypes.c_int(nnz),
        rowPtr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        colInd.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        val.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int(nSample),
        PBs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_double(betaTotalVariationDistance),
        ctypes.c_int(randSeed),
    )

    return PBs


###
# Exact null sampler (C).
###

def _setExactSignatures():
    if not hasattr(lib, "pommExactPrepare"):
        raise RuntimeError(
            "libPOMM.so predates the exact null sampler (pomm_exact_core.h). "
            "Rebuild it in this directory: rm -f libPOMM.o libPOMM.so && make libPOMM.so")
    ip = ctypes.POINTER(ctypes.c_int)
    up = ctypes.POINTER(ctypes.c_uint32)
    dp = ctypes.POINTER(ctypes.c_double)
    lp = ctypes.POINTER(ctypes.c_longlong)
    lib.pommExactPrepare.argtypes = [ctypes.c_int, ip, ip, ip, dp, ip, ip, dp, up, up]
    lib.pommExactPrepare.restype = ctypes.c_int
    lib.pommExactNullPb.argtypes = [
        ctypes.c_int, ip, ip, ip, ip, dp, up, up, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_int, ctypes.c_int, dp, lp,
    ]
    lib.pommExactNullPb.restype = ctypes.c_int
    lib.pommExactObservedPb.argtypes = [
        ctypes.c_int, ip, ip, ip, ip, dp, ctypes.c_int, ctypes.c_int, ip, ip,
        dp, ctypes.c_double, dp, ip,
    ]
    lib.pommExactObservedPb.restype = ctypes.c_double
    fp = ctypes.POINTER(ctypes.c_float)
    lib.pommExactNullPbSingle.argtypes = [
        fp if k == 5 else kind
        for k, kind in enumerate(lib.pommExactNullPb.argtypes)]
    lib.pommExactNullPbSingle.restype = ctypes.c_int
    lib.pommExactObservedPbSingle.argtypes = [
        ctypes.c_int, ip, ip, ip, ip, fp, ctypes.c_int, ctypes.c_int, ip, ip,
        ip, ctypes.c_double, ip,
    ]
    lib.pommExactObservedPbSingle.restype = ctypes.c_double


_setExactSignatures()


def _resolveNullSampler(sampler=None):
    sampler = (nullSampler if sampler is None else str(sampler)).lower()
    if sampler not in ("exact", "enumeration"):
        raise ValueError("nullSampler must be 'exact' or 'enumeration'")
    return sampler


def _normalizeSeed(seed):
    """Return a 64-bit sampling seed; None draws one from the clock."""
    if seed is None:
        now = time.time_ns()
        seed = (now ^ (now >> 32)) & 0xFFFFFFFF
    return int(seed) & 0xFFFFFFFFFFFFFFFF


def _uniqueSequenceCounts(osIn):
    """Distinct sequences (first-seen order) and their counts, in O(n)."""
    counts = {}
    for seq in osIn:
        key = tuple(int(x) for x in seq)
        counts[key] = counts.get(key, 0) + 1
    return list(counts.keys()), np.asarray(list(counts.values()), dtype=np.float64)


def prepareExactObservations(osIn):
    """Pack the observed data once for repeated exact P_b evaluations."""
    unique, counts = _uniqueSequenceCounts(osIn)
    offsets = np.zeros(len(unique) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(seq) for seq in unique])
    if offsets[-1] > np.iinfo(np.int32).max:
        raise ValueError("observed sequences exceed int32 token capacity")
    tokens = np.ascontiguousarray(
        [x for seq in unique for x in seq] or [0], dtype=np.int32)
    return {
        'unique': unique,
        'counts': np.ascontiguousarray(counts),
        'tokens': tokens,
        'offsets': np.ascontiguousarray(offsets, dtype=np.int32),
        'nSeq': int(len(osIn)),
    }


def prepareExactModel(S, P):
    """CSR rows sorted by target symbol, with per-row alias tables.

    Sampled sequences depend only on (seed, stream, replicate).
    """
    sym = np.ascontiguousarray(S, dtype=np.int32)
    N = len(sym)
    if N < 2 or sym[0] != 0 or sym[1] != -1:
        raise ValueError("S must begin with the start (0) and end (-1) states")
    if isinstance(P, _RefittedPair):
        # connections() is sorted by (row, column), unique and normalized.
        # Build the CSR arrays without materializing and scanning N x N.
        source, target, val = P.connections()
        rowPtr = np.empty(N + 1, dtype=np.int32)
        rowPtr[0] = 0
        np.cumsum(np.bincount(source, minlength=N), out=rowPtr[1:])
        colInd = np.ascontiguousarray(target, dtype=np.int32)
        val = np.ascontiguousarray(val, dtype=np.float64)
    else:
        P = np.asarray(P, dtype=np.float64)
        if P.shape != (N, N):
            raise ValueError(f"P must have shape ({N}, {N})")
        # Dense nonzeros already come in CSR order, without duplicates.
        source, target = np.nonzero(P)
        rowPtr = np.empty(N + 1, dtype=np.int32)
        rowPtr[0] = 0
        np.cumsum(np.bincount(source, minlength=N), out=rowPtr[1:])
        colInd = target.astype(np.int32)
        val = P[source, target]
    nnz = len(val)
    col = np.empty(max(nnz, 1), dtype=np.int32)
    colSym = np.empty(max(nnz, 1), dtype=np.int32)
    vals = np.empty(max(nnz, 1), dtype=np.float64)
    alias = np.empty(max(nnz, 1), dtype=np.uint32)
    thresh = np.empty(max(nnz, 1), dtype=np.uint32)
    ip = ctypes.POINTER(ctypes.c_int)
    capacity = lib.pommExactPrepare(
        N, sym.ctypes.data_as(ip), rowPtr.ctypes.data_as(ip),
        colInd.ctypes.data_as(ip),
        val.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        col.ctypes.data_as(ip), colSym.ctypes.data_as(ip),
        vals.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        alias.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        thresh.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
    )
    if capacity <= 0:
        raise ValueError(f"exact sampler could not prepare the model (status {capacity})")
    return {'N': N, 'sym': sym, 'rowPtr': rowPtr, 'col': col, 'colSym': colSym,
            'val': vals, 'valSingle': vals.astype(np.float32), 'alias': alias, 'thresh': thresh, 'nnz': nnz,
            'capacity': int(capacity)}


def exactObservedPb(model, observations, beta=None):
    """Observed P_b with exact sequence probabilities (no tie tolerance)."""
    beta = betaTotalVariationDistance if beta is None else beta
    ip = ctypes.POINTER(ctypes.c_int)
    dp = ctypes.POINTER(ctypes.c_double)
    status = ctypes.c_int(0)
    head = [model['N'], model['sym'].ctypes.data_as(ip),
            model['rowPtr'].ctypes.data_as(ip), model['col'].ctypes.data_as(ip),
            model['colSym'].ctypes.data_as(ip)]
    data = [model['capacity'], len(observations['unique']),
            observations['tokens'].ctypes.data_as(ip),
            observations['offsets'].ctypes.data_as(ip)]
    if exactPrecision == "single":
        counts = np.ascontiguousarray(observations['counts'], dtype=np.int32)
        value = lib.pommExactObservedPbSingle(
            *head, model['valSingle'].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            *data, counts.ctypes.data_as(ip), float(beta), ctypes.byref(status))
    else:
        value = lib.pommExactObservedPb(
            *head, model['val'].ctypes.data_as(dp), *data,
            observations['counts'].ctypes.data_as(dp), float(beta), None,
            ctypes.byref(status))
    if status.value != 0:
        raise RuntimeError(f"exact observed P_b failed (status {status.value})")
    return float(value)


def _exactSamplingThreads():
    configured = os.environ.get("POMM_SAMPLING_THREADS")
    if configured is None:
        return max(1, nProc)
    threads = int(configured)
    if threads <= 0:
        raise ValueError("POMM_SAMPLING_THREADS must be positive")
    return threads


def _exactNullC(models, nSeq, nSample, *, seed, streams, sampleOffset=0,
                beta=None):
    """C exact null for several models: array (len(models), nSample).

    Replicate r of model c depends only on (seed, streams[c], sampleOffset+r),
    so the split over threads never changes the result.
    """
    beta = betaTotalVariationDistance if beta is None else beta
    out = np.empty((len(models), int(nSample)), dtype=np.float64)
    events = np.zeros((len(models), 3), dtype=np.int64)
    threads = _exactSamplingThreads()
    chunk = max(16, -(-int(nSample) // max(1, 4 * threads)))
    tasks = [(c, start, min(chunk, int(nSample) - start))
             for c in range(len(models)) for start in range(0, int(nSample), chunk)]
    ip = ctypes.POINTER(ctypes.c_int)
    up = ctypes.POINTER(ctypes.c_uint32)
    dp = ctypes.POINTER(ctypes.c_double)
    lp = ctypes.POINTER(ctypes.c_longlong)

    def run(task):
        c, start, count = task
        m = models[c]
        local = np.zeros(3, dtype=np.int64)
        target = out[c, start:start + count]
        if exactPrecision == "single":
            sampler, values = lib.pommExactNullPbSingle, m['valSingle'].ctypes.data_as(
                ctypes.POINTER(ctypes.c_float))
        else:
            sampler, values = lib.pommExactNullPb, m['val'].ctypes.data_as(dp)
        status = sampler(
            m['N'], m['sym'].ctypes.data_as(ip), m['rowPtr'].ctypes.data_as(ip),
            m['col'].ctypes.data_as(ip), m['colSym'].ctypes.data_as(ip),
            values, m['alias'].ctypes.data_as(up),
            m['thresh'].ctypes.data_as(up), m['capacity'], int(nSeq), float(beta),
            ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF),
            ctypes.c_uint64(int(streams[c]) & 0xFFFFFFFFFFFFFFFF),
            ctypes.c_uint64(int(sampleOffset) + start), int(count),
            int(exactMaxSequenceLength), target.ctypes.data_as(dp),
            local.ctypes.data_as(lp),
        )
        if status != 0:
            raise RuntimeError(f"exact C sampler failed (status {status})")
        return c, local

    if len(tasks) == 1:
        results = [run(tasks[0])]
    else:
        with ThreadPoolExecutor(max_workers=min(threads, len(tasks))) as pool:
            results = list(pool.map(run, tasks))
    for c, local in results:
        events[c] += local
    return out, events


def _reportExactEvents(events):
    total = np.atleast_2d(events).sum(axis=0)
    if total[0] or total[1]:
        print(f' WARNING: exact sampler scored {int(total[0])} sequence(s) longer than '
              f'{exactMaxSequenceLength} symbols and {int(total[1])} dead-end '
              'sequence(s) as probability 0. The model may not terminate reliably.')


def _samplingLooks(nSample, pooledPair, stage4Schedule="baseline"):
    """Share the early-decision error allowance across Stage 4's extra looks."""
    looks = [n for n in earlyLooks if n < nSample]
    if stage4Schedule != "baseline" and looks:
        checks = [n for n in STAGE4_SCHEDULES[stage4Schedule] if n < nSample]
        return checks, earlyDecisionError * len(looks) / len(checks)
    if not pooledPair or not looks:
        return looks, earlyDecisionError
    # Every candidate competes for highest p, so eliminate clear decisions
    # promptly. The fresh final test never takes these interim looks.
    checks = [n for n in (128, 500, 1500, 3500, 6000) if n < nSample]
    if len(checks) <= len(looks):
        return looks, earlyDecisionError
    return checks, earlyDecisionError * len(looks) / len(checks)


def _pairSamplingPlan(nSample, pooledPair, stage4Schedule, pairCap):
    # Keep G1c's per-look bounds and sample offsets. Only truncate the tail;
    # recomputing the error budget with a smaller nSample changes earlier tests.
    looks, error = _samplingLooks(nSample, pooledPair, stage4Schedule)
    if pairCap is not None and pairCap < nSample:
        # G5d ends between two scheduled looks. Its cap is the terminal
        # decision, not an additional interim check on the full schedule.
        if pairCap not in looks and not (stage4Schedule == "G1c" and
                                        pairCap in STAGE4_FIRST_PASS_CAPS.values()):
            raise ValueError("pairCap must be an interim look or a supported G1c cap")
        looks = [n for n in looks if n < pairCap]
        nSample = pairCap
    return looks, error, nSample


def _decidedEarly(hits, n, threshold, error=None):
    """True if n samples settle on which side of ``threshold`` p lies."""
    error = earlyDecisionError if error is None else error
    lower, upper = _earlyBounds(hits, n, error)
    return bool(lower > threshold or upper < threshold)


@lru_cache(maxsize=4096)
def _earlyBounds(hits, n, error):
    """The same hit count at a given look has identical binomial limits."""
    lower = 0.0 if hits == 0 else dist.beta.ppf(error, hits, n - hits + 1)
    upper = 1.0 if hits == n else dist.beta.ppf(1 - error, hits + 1, n - hits)
    return lower, upper


def _pairDecision(hits, n, threshold, error, confirmBelow, firstLook=earlyLooks[0]):
    # A clear rejection at this threshold may be too uncertain to retire.
    # For a very low first estimate, take one more look before recording it.
    if confirmBelow and n == firstLook and hits < n * confirmBelow:
        if _earlyBounds(hits, n, error)[1] >= confirmBelow:
            return False
    return _decidedEarly(hits, n, threshold, error)


def _exactPValue(S, P, osIn, nSample, *, seed, threshold=None, observations=None,
                 pooledPair=False, confirmBelow=0., stage4Schedule="baseline", pairCap=None):
    """pv, sorted null, observed P_b (+tolerance) with the exact null.

    With ``threshold`` the sampling stops as soon as p is clearly above or
    below it. Replicate r depends only on (seed, r), so the looks extend one
    sample and the result does not depend on the number of threads.
    """
    if observations is None:
        observations = prepareExactObservations(osIn)
    seed = _normalizeSeed(seed)
    model = prepareExactModel(S, P)
    PbT = exactObservedPb(model, observations) + pbTieTolerance
    looks, error, nSample = _pairSamplingPlan(
        int(nSample), pooledPair, stage4Schedule, pairCap if threshold is not None else None)
    if threshold is None:
        looks = []
    parts, done = [], 0
    for n in [*looks, nSample]:
        sampled, events = _exactNullC(
            [model], observations['nSeq'], n - done, seed=seed, streams=[0],
            sampleOffset=done)
        _reportExactEvents(events)
        parts.append(sampled[0])
        done = n
        hits = sum(int(np.count_nonzero(x <= PbT)) for x in parts)
        if n < nSample and _pairDecision(hits, n, threshold, error, confirmBelow, looks[0]):
            break
    return hits / done, np.sort(np.concatenate(parts)), PbT


def getMaxLenSeqs(osIn):
    maxLenSeqs = 0
    for ss in osIn:
        if len(ss) > maxLenSeqs:
            maxLenSeqs = len(ss)
    return maxLenSeqs
                                        

""" 
pv, PBs, PbT = getPVSampledSeqsPOMM((S, P, osIn)

    get the p-value of the observed seqeunces against the Pb of the sampled sequences for a given POMM
    This method is through generating sequences from POMM

    Inputs:
    S       - state vector
    P       - transition probabilities
    osIn    - observed sequence

    Returns:
        pv  - p-value of the observed sequence on the model.
        PBs - modified sequence completeness sampled
        PbT - sequence completeness of the observed sequences.

"""
def _evaluatePairwiseCandidatesC(
    candidates, S, osIn, nSample, *, samplingSeed=None,
    sequenceBackend="c", sequenceDevice=None, nullSampler=None,
    threshold=None, observations=None, confirmBelow=0., stage4Schedule="baseline", pairCap=None
):
    """Yield pairwise-merge results one at a time (torchless).

    Each candidate is enumerated once and its Pb null is sampled across threads
    via _sampleModifiedCompletenessThreaded -- no per-worker re-enumeration and
    no process-spawn/pickle overhead. The generator retains only the current
    candidate/result, while the caller retains only the best result.

    With the exact null sampler (the default) ``threshold`` allows an early
    decision, and ``observations`` is prepareExactObservations(osIn).
    """
    exact = _resolveNullSampler(nullSampler) == "exact"
    N = len(osIn)
    sampling_started = False
    for cand in candidates:
        if not sampling_started:
            print("\n Computing pv. Sampling (threaded, per candidate)...")
            sampling_started = True
        P = cand if exact and isinstance(cand, _RefittedPair) else cand["P"]
        if exact:
            pv, PBs, PbT = _exactPValue(
                S, P, osIn, nSample, seed=samplingSeed, threshold=threshold,
                observations=observations, pooledPair=not isinstance(cand, _RefittedPair),
                confirmBelow=confirmBelow, stage4Schedule=stage4Schedule, pairCap=pairCap)
            r = type(cand)(cand)
            r.update({"pv": pv, "PBs": PBs, "PbT": PbT})
            yield r
            continue
        PBs = np.sort(
            _sampleModifiedCompletenessThreaded(
                S, P, N, nSample, samplingSeed=samplingSeed
            )
        )
        PbT = computeModifiedSequenceCompleteness(
            S, P, osIn,
            sequenceBackend=sequenceBackend, sequenceDevice=sequenceDevice,
        ) + 1e-10
        jj = np.searchsorted(PBs, PbT, side="right")
        pv = jj / len(PBs)
        r = type(cand)(cand)      # a refitted pair makes its P when asked
        r.update({"pv": pv, "PBs": PBs, "PbT": PbT})
        yield r


def getPVSampledSeqsPOMM(
    S, P, osIn, nSample=10000, *, samplingBackend="c",
    samplingDevice=None, samplingSeed=None, samplingBatchSize=None,
    sequenceBackend="c", sequenceDevice=None, samplingWorkerCount=None,
    nullSampler=None, threshold=None, observations=None, pooledPair=False,
    confirmBelow=0., stage4Schedule="baseline", pairCap=None
):
    N = len(osIn)

    print("\n Computing pv. Sampling...")

    if samplingBackend.lower() != "c":
        raise ValueError("C-only build: only samplingBackend='c' is supported")
    if _resolveNullSampler(nullSampler) == "exact":
        # ``threshold`` allows an early decision; ``observations`` is
        # prepareExactObservations(osIn).
        return _exactPValue(S, P, osIn, nSample, seed=samplingSeed, pooledPair=pooledPair,
                            confirmBelow=confirmBelow, stage4Schedule=stage4Schedule, pairCap=pairCap,
                            threshold=threshold, observations=observations)

    # Pure C: enumerate once, sample across threads (no per-worker
    # re-enumeration, no process spawn/pickle overhead).
    PBs = np.sort(_sampleModifiedCompletenessThreaded(
        S, P, N, nSample, samplingSeed=samplingSeed,
        workerCount=samplingWorkerCount
    ))

    print("getting PbT...")
    PbT = computeModifiedSequenceCompleteness(
        S, P, osIn, sequenceBackend=sequenceBackend,
        sequenceDevice=sequenceDevice
    )
    PbT += 1e-10

    jj = np.searchsorted(PBs, PbT, side='right')
    pv = jj / len(PBs)

    return pv, PBs, PbT
    
    
    
# get the p-value of the observed seqeunces on the POMM 
# by generating sequences from the POMM. Compute the distribution of the distances. 
# Then calculate the distance of the observed sequence.
# Use this to compute the p-value.  
# Inputs:
#   S, state vector
#   P, transition probabilities
#   osIn, observed sequence
#   nSample, number of samples, default 10000
# Returns:
#   pv, p-value of the observed sequence on the model.
#   D, the distances of the sampled sequences
#   ddT, the distance of the observed sequences. 
def getPVSampledSeqsPOMMTotalVariationDistance(S, P, osIn,nSample = 10000):
    print('Getting p-value using total variation distance...')
    NS = computeNumTasksProc(nSample,nProc)
    N = len(osIn)
    Params = [[S, P, N, NS[ii]] for ii in range(nProc)]

    # LEGACY multiprocessing path: total-variation statistic, NOT the default
    # NGramPOMMSearch flow (that uses the torchless threaded
    # _sampleModifiedCompletenessThreaded).  Left on Pool intentionally; convert
    # to the threaded sampler only if this statistic is put back into use.
    pool = Pool(processes = nProc)
    res = pool.map(getTotalVariationDistanceSamplingModel,Params,chunksize = 1)
    pool.close()
    pool.join()
    
    DDs = [dd for DDDs in res for dd in DDDs]   
    DDs = np.sort(DDs)[::-1]

    ddT = computeTotalVariationDistance(S,P,osIn)       
    ddT -= 1e-10    # in case all dd's sampled are tied, we want the target dd not swamped in numerical noise!
    for jj in range(len(DDs)):
        if DDs[jj] < ddT:
            break
    pv = 1.0 * jj/len(DDs)
    return pv, DDs, ddT 
    
def generateSequencePOMMFun(Params):
    S,P,N,nS = Params
    osS = []
    for isam in range(nS):  
        osT = generateSequencePOMM(S,P,N)
        osS.append(osT)
    return osS  
    
# generegate nSample sets of N sequences from the POMM. 
# Inputs:
#   S - state vector
#   P - transition matrix
#   N - number of sequences in each set.
#   nSample - number of sets sampled. 
#   nProc - number of processes used. 
def generateSequenceSamples(S,P,N,nSample=10000):
    NS = computeNumTasksProc(nSample,nProc)
    Params = [[S, P, N, NS[ii]] for ii in range(nProc)]
    # LEGACY multiprocessing path: sequence generation for the total-variation
    # statistic, NOT the default NGramPOMMSearch flow.  Would need a reentrant C
    # sequence generator to move onto threads; left on Pool while unused.
    pool = Pool(processes = nProc)
    res = pool.map(generateSequencePOMMFun,Params,chunksize = 1)
    pool.close()
    pool.join()
    
    osSampled = [ss for osS in res for ss in osS]   
    return osSampled    

# find the probability of finding a sub string in observed sequences. 
# assuming all strings are numeric, the start is 0, the end is -1
def ProbFindingSubString(osIn,Subs):
    nFound = 0
    if not isinstance(Subs[0],list):
        Subs = [Subs]

    N = len(osIn)
    for ss in osIn:
        ss = [0] + ss + [-1]
        ss = np.array(ss)
        
        for subs in Subs:
            flag = 0
            m = len(subs)   
            subs = np.array(subs)      
            for ii in range(len(ss) - m + 1):
                if sum(abs(ss[ii:ii+m] - subs)) == 0:
                    nFound += 1
                    flag = 1
                    break   # do not count multiple occurance.
            if flag == 1:
                break    
                        
    pp = nFound * 1.0/N
    return pp

def computePsStatsInSamplesFun(Params):
    osSamples,ss = Params
    PPs = []
    for osT in osSamples:
        Ps = ProbFindingSubString(osT,ss)
        PPs.append(Ps)
    return PPs
    
# compute the Ps of subsequence ss in the sampled seqeunces, return confidence intervals. 
# Inputs:
#   osTSamples - sampled sequences
#   ss - subsequence
#   Ps0 - Ps of the subsequence in the observed set
#   nProc - number of process used
# Returns:
#   pv - p-value of the observed Ps0 being larger than the smapled. 
#   pL - lower bound of Ps in 95% confidence interval
#   pS - upper bound of Ps in 95% confidence interval   
def computePsStatsInSamples(osTSamples,ss,Ps0):

    nSamples = len(osTSamples)
    NS = computeNumTasksProc(nSamples,nProc)
    osTS =[[] for ii in range(nProc)]
    ii = 0
    jj = 0
    for ipp in range(nProc):
        jj += NS[ipp] 
        for kk in range(ii,jj):
            osTS[ipp].append(osTSamples[kk])
        ii = jj             
    Params = [[osTS[ii], ss] for ii in range(nProc)]

    # LEGACY multiprocessing path: total-variation statistic, NOT the default
    # NGramPOMMSearch flow.  computePsStatsInSamplesFun is pure-Python, so this
    # one could move to threads trivially if the statistic is put back into use.
    pool = Pool(processes = nProc)
    res = pool.map(computePsStatsInSamplesFun,Params,chunksize = 1)
    pool.close()
    pool.join()
    
    PP3 = []
    for PPS in res:
        PP3 += PPS
        
    PP3 = np.sort(PP3)
    for j3 in range(len(PP3)):
        if PP3[j3] > Ps0+1e-10:
            break
    pv = 1.0 * j3/len(PP3)
    pL = PP3[int(len(PP3)* 0.025)]
    pU = PP3[int(len(PP3)* 0.975)]
    pMedian = np.median(PP3)
                    
    return pv, pL, pU, pMedian


""" 
    S, P, SnumVis = constructNGramPOMM(osIn, ng);

    Constructs ngram POMM model from the sequences osIn.
    Inputs:

        osIn    - observed sesequences
        ng      - length of order of the ngram Markov model. ng=1 is the Markov model, ng=2 is the 2nd order Markov model, etc
    
    Returns:
    
        S       - State vector
        P       - Transition probabilities
        SnumVis - number of times a state visited. 
    
"""
def constructNGramPOMM(osIn, ng):   
    
    S2 = [0,-1]
    StateVecList = [[0],[-1]]
    StateNumVisits = [0, 0]
    StateIDs = []
    StateTransitionCounts = {}
    idmax = 1
    
    for seq in osIn:
        seq = [0] + seq + [-1]
        ii = 0
        for kk in range(1,len(seq)+1):
            if kk < ng:
                vec = seq[:kk]
            else:
                vec = seq[kk-ng:kk]
            if vec[-1] == -1:
                vec = [-1]
            
            if vec in StateVecList:
                jj = StateVecList.index(vec)
                StateNumVisits[jj] += 1
            else:
                StateVecList.append(vec)
                StateNumVisits.append(1)
                S2.append(vec[-1])
                idmax += 1
                jj = idmax
            if (ii,jj) in StateTransitionCounts.keys():
                StateTransitionCounts[(ii,jj)] += 1
            else:
                StateTransitionCounts[(ii,jj)] = 1
            ii = jj
                
    # construct the transition matrix. 
    P2 = np.zeros((len(S2),len(S2)))
    for (ii,jj) in StateTransitionCounts.keys():
        P2[ii,jj] = StateTransitionCounts[(ii,jj)]
    P2[0,0] = 0         
    P2 = normP(P2)
            
    # reorder the states. 
    P = np.zeros((len(S2),len(S2)))
    iids = np.argsort(S2[2:], kind='stable')   # same order on every machine
    S = [S2[kk+2] for kk in iids]
    S = [0,-1] + S
    SnumVis = [StateNumVisits[2:][kk] for kk in iids]
    SnumVis = StateNumVisits[:2]+SnumVis
    
    iids = iids + 2
    iids = [0,1] + list(iids)
    for i in range(len(S)):
        for j in range(len(S)):
            ii = iids[i]
            jj = iids[j]
            P[i,j] = P2[ii,jj]
            
    return S, P, SnumVis    
    
        
""" 
    S, P, SnumVis = constructNGramPOMMC(osIn, ng);

    Callinng C function to constructs ngram POMM model from the sequences osIn.
    Inputs:

        osIn    - observed sesequences
        ng      - length of order of the ngram Markov model. ng=1 is the Markov model, ng=2 is the 2nd order Markov model, etc
    
    Returns:
    
        S       - State vector
        P       - Transition probabilities
        SnumVis - number of times a state visited. 
    
"""

lib.constructNGramPOMMC.argtypes = [
    ctypes.c_int, 
    ctypes.POINTER(ctypes.c_int),
    ctypes.c_int
]

class ThreeArrays(ctypes.Structure):
    _fields_ = [("N", ctypes.c_int),
                ("S", ctypes.POINTER(ctypes.c_int)),
                ("P", ctypes.POINTER(ctypes.c_double)),
                ("StateNumVis", ctypes.POINTER(ctypes.c_int))
            ]

lib.constructNGramPOMMC.restype = ctypes.POINTER(ThreeArrays)


def constructNGramPOMMC(osIn, ng):
    
    #concatenate the sequences into a long int array. sequence sequence is flanked by 0...-1
    osInC =[]
    for i in range(len(osIn)):
        osInC.append(0)
        osInC += list(osIn[i])
        osInC.append(-1)
    osInC = np.array(osInC).astype(np.int32)
    nSeq = len(osInC)
            
    A = lib.constructNGramPOMMC(
        ctypes.c_int(nSeq), 
        osInC.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ctypes.c_int(ng)
    )
    
    # transfer the data from C memory to Python memory. 
    N = A.contents.N
    S2 = [A.contents.S[i] for i in range(N)]
    P2 = [A.contents.P[i] for i in range(N * N)]
    P2 = np.array(P2).reshape(N,N)
    StateNumVisits = [A.contents.StateNumVis[i] for i in range(N)]

    # free memory allocated in the C code.  
    lib.freeThreeArrays.argtypes = [ctypes.POINTER(ThreeArrays)]
    lib.freeThreeArrays(A)
    
    # reorder the states. 
    P = np.zeros((len(S2),len(S2)))
    iids = np.argsort(S2[2:], kind='stable')   # same order on every machine
    S = [S2[kk+2] for kk in iids]
    S = [0,-1] + S
    SnumVis = [StateNumVisits[2:][kk] for kk in iids]
    SnumVis = StateNumVisits[:2]+SnumVis
    iids = iids + 2
    iids = [0,1] + list(iids)
    for i in range(len(S)):
        for j in range(len(S)):
            ii = iids[i]
            jj = iids[j]
            P[i,j] = P2[ii,jj]
        
    print(' S=',S)  
    
    return S, P, SnumVis
    
        
def AdjustTransProbWithBWKeepConnections(S,P,osIn,nRerun=50,Pcut=0.001):
    N = len(S)
    P, ml, Pc, stdml, ML = BWPOMMCParallel(S,osIn, Pcut= 0.001, nRerun=nRerun)    
    S, P = removeUnreachableStates(S,P)    
    return S, P, Pc

    
# save NGramPOMMSearch intermediate results to file. 
def saveNGramPOMMSearchRes(S,P,ng,pv,PbT,SnumVis,fnSave):
    if fnSave[-5:] != '.json':
        fnSave += '.json'
    res = {}    
    res["S"] = S
    res["ng"] = ng
    res["pv"] = pv
    res["PbT"] = PbT
    res["P"] = P.tolist()
    res["SnumVis"] = SnumVis        
    # save results to file. 
    print('Saving NGramPOMMSearchRes results to ',fnSave)
    json_object = json.dumps(res, indent=4)
    with open(fnSave, "w") as outfile:
        outfile.write(json_object)
        
# read the results.
def readNGramPOMMSearchRes(fnSave):
    with open(fnSave,"r") as fpt:
        res = json.load(fpt)
    
    S = res["S"]
    ng = res["ng"]
    pv = res["pv"]
    PbT = res["PbT"]
    P = np.array(res["P"],dtype="float64")
    SnumVis = res["SnumVis"]        
    
    return S, P, ng, pv, PbT, SnumVis   
    
    
"""
 compute AIC score given the model. 
 parameters:
    S - state vectorr
    P - transition probabilities
    osIn - observed sequences
 return:
    AIC
"""
def computeAIC(S,P,osU,osK):
    
    N = len(S)
    K = (N-2)*(N-2) + 2 * (N-2) - N     # number of non-zero elements in the transition matrix. Take into account the transition prorbabilities normalize.   

    # compute the log maximum likelihood of all sequences. 
    ml = computeLogLike(S,P,osU,osK)
    
    # AIC
    AIC = 2*K - 2*ml
    return AIC

      
# save NGramPOMMSearch intermediate results to file. 
def saveMinPOMMSimpDeleteStates(S,P,ng,pv,PbT,Pc,fnSave):
    if fnSave[-5:] != '.json':
        fnSave += '.json'
    res = {}    
    res["S"] = S
    res["ng"] = ng
    res["pv"] = pv
    res["PbT"] = PbT
    res["Pc"] = Pc      
    res["P"] = P
    # save results to file. 
    print('Saving MinPOMMSimpDeleteStates results to ',fnSave)
    json_object = json.dumps(res, indent=4)
    with open(fnSave, "w") as outfile:
        outfile.write(json_object)
        
# read the results.
def readMinPOMMSimpDeleteStates(fnSave):
    with open(fnSave,"r") as fpt:
        res = json.load(fpt)
    
    S = res["S"]
    ng = res["ng"]
    pv = res["pv"]
    PbT = res["PbT"]
    Pc = res["Pc"]      
    P = res["P"]
    
    return S, P, ng, pv, PbT, Pc    
    
    
"""
 check if all states lead to the end state. 
 Input:
    S - state vector.
    C - connectivity matrix. 
 Return:
    iReach - 1, all states can be reached; 0, infinite loop detected. 
"""
def checkEndStateReachability(S,C):
    SReached = []
    SFront = [1]
    while 1:
        flag = 0
        SFront2 = []
        for jj in SFront:
            iid = np.where(C[:,jj] == 1)[0]
            for ii in iid:
                if ii not in SReached:
                    SReached.append(ii)
                    SFront2.append(ii)
                    flag = 1
        if flag == 0:
            break
        SFront = SFront2            
    iReach = 1
    for ii in range(len(S)):
        if ii == 1:
            continue
        if ii not in SReached:
            iReach = 0
            break
    return iReach   
    
    
# get unique sequences osU, counts, osK, and unique symbols symU from sequence osIn.
def getUniqueSequences(osIn):
    """Return the unique sequences, in order of first appearance, how often each
    occurs, and the sorted symbols."""
    index = {}
    osU = []
    osK = []
    for ss in osIn:
        ss = np.array(ss)
        kk = index.setdefault(tuple(ss.tolist()), len(osU))
        if kk < len(osU):
            osK[kk] += 1
        else:
            osU.append(ss)
            osK.append(1)
    symU = np.unique(np.concatenate(osU)) if osU else np.array([])
    symU = symU.astype(int)
    return osU,osK,symU 
    
def getUniqueSequencesByStartSymbol(osIn, ng):
    """
    Find all unique symbols in osIn.
    For each symbol sm, find unique subsequences that start with sm
    and have maximum length ng.

    Parameters
    ----------
    osIn : list
        List of sequences. Each sequence can be a list or numpy array of ints.
    ng : int
        Maximum subsequence length.

    Returns
    -------
    seqDict : dict
        Dictionary keyed by symbol.
        For each symbol sm:
            seqDict[sm]['osU'] = list of unique subsequences (lists)
            seqDict[sm]['osK'] = counts of those subsequences
    symU : numpy array
        Sorted unique symbols in osIn.
    """

    # collect all unique symbols
    symU = set()
    for ss in osIn:
        if len(ss) > 0:
            symU.update(int(x) for x in ss)
    symU = sorted(symU)    

    # initialize dictionary
    seqDict = {}
    for sm in symU:
        seqDict[sm] = []
        
    # collect unique subsequences by starting symbol
    for ss in osIn:
        L = len(ss)

        for i in range(L):
            sm = int(ss[i])
            if sm == -1:
                break

            # subsequence starting at i, truncated to max length ng
            j = i + ng
            if j > L:
                j = L
                sub = list(ss[i:L])+[-1]
            else:
                sub = list(ss[i:j])            
            if sub not in seqDict[sm]:
                seqDict[sm].append(sub)

    return seqDict, symU
        
    
# get the confidence intervals of the probabilities of unique sequences
# Input
#   osK - counts of the occurances of unique sequences
#   alpha - significance level
# Output
#   pL - array, lower bounds of the confidence intervals
#   pU - array, upper bounds of the confidence intervals. 
def getUniuqeSequencesProbConfidenceIntervals(osK, alpha):
    N = sum(osK)    # total number of sequence. 
    pL = []
    pU = []
    for k in osK:
        # Clopper-Pearson bound
        p_lower = dist.beta.ppf(alpha/2.0, k, N-k+1) 
        p_upper = dist.beta.ppf(1-alpha/2.0, k+1, N-k)
        # Bayesian bound
        #p_lower = dist.beta.ppf(alpha/2, k+1, N-k+1) 
        #p_upper = dist.beta.ppf(1-alpha/2, k+1, N-k+1)
            
        pL.append(p_lower)
        pU.append(p_upper)
    return pL, pU       
    
# set parameter types
lib.BWPOMMC.argtypes = [
    ctypes.c_int,                       # nSeq
    ctypes.POINTER(ctypes.c_int),       # osIn
    ctypes.c_int,                       # nU
    ctypes.POINTER(ctypes.c_int),       # osK
    ctypes.c_int,                       # N
    ctypes.POINTER(ctypes.c_int),       # stateSyms
    ctypes.POINTER(ctypes.c_double),    # P (in/out)
    ctypes.c_double,                    # pTol
    ctypes.c_int,                       # maxIter
    ctypes.c_int,                       # randSeed
    ctypes.POINTER(ctypes.c_int),       # nUnreachable (out)
    ctypes.POINTER(ctypes.c_int),       # nIterations (out)
]
lib.BWPOMMC.restype = ctypes.c_double

# double BWPOMMCSparse(int nSeq, const int *osIn, int nU, const int *osK, int N,
#                      const int *stateSyms, double *P, double pTol, int maxIter,
#                      int *nUnreachable, int *nIterations);
lib.BWPOMMCSparse.argtypes = [
    ctypes.c_int, ctypes.POINTER(ctypes.c_int),
    ctypes.c_int, ctypes.POINTER(ctypes.c_int),
    ctypes.c_int, ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
]
lib.BWPOMMCSparse.restype = ctypes.c_double

# int BWPOMMCMergedPair(...): merges two states and refits, see libPOMM.h
lib.BWPOMMCMergedPair.argtypes = (
    [ctypes.c_int, ctypes.POINTER(ctypes.c_int)] * 2
    + [ctypes.c_int] + [ctypes.POINTER(ctypes.c_int)] * 3
    + [ctypes.POINTER(ctypes.c_double)] + [ctypes.c_int] * 2
    + [ctypes.c_double] * 3 + [ctypes.c_int]
    + [ctypes.POINTER(ctypes.c_int)] * 2 + [ctypes.POINTER(ctypes.c_double)]
    + [ctypes.POINTER(ctypes.c_ubyte), ctypes.POINTER(ctypes.c_int),
       ctypes.POINTER(ctypes.c_double)] + [ctypes.POINTER(ctypes.c_int)] * 2
)
lib.BWPOMMCMergedPair.restype = ctypes.c_int
if hasattr(lib, "BWPOMMCPlannedGroup"):
    # Same graph and output arguments, no pair indices/weights, plus plan status.
    _pairArgs = lib.BWPOMMCMergedPair.argtypes
    lib.BWPOMMCPlannedGroup.argtypes = (
        _pairArgs[:9] + _pairArgs[13:] + [ctypes.POINTER(ctypes.c_int)])
    lib.BWPOMMCPlannedGroup.restype = ctypes.c_int


def BWPOMMCFun(Params):
    
    pTol         = 1e-4    # phase 1 convergence (loose, since pruning dominates)
    maxIter      = 10000    # safety cap; usually exits much sooner
    
    osU, osK, S, P, pTol, maxIter = Params
    N = len(S)
    S = np.array(S).astype(np.int32)
    P = np.array(P)
    osIn =[]
    for i in range(len(osU)):
        osIn.append(0)
        osIn += list(osU[i])
        osIn.append(-1)
    osIn = np.array(osIn).astype(np.int32)
    osK = np.array(osK).astype(np.int32)
    nU = len(osK)
    randSeed = int(rand() * 100000);
    nSeq = len(osIn)

    t1 = time.time()
    # call the C function.

    nUnreachable = ctypes.c_int(0)
    nIterations = ctypes.c_int(0)

    ml = lib.BWPOMMC(ctypes.c_int(nSeq), osIn.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), \
                     ctypes.c_int(nU), osK.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), \
                     ctypes.c_int(N), S.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), \
                     P.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), \
                     ctypes.c_double(pTol), ctypes.c_int(maxIter), ctypes.c_int(randSeed), \
                     ctypes.byref(nUnreachable), ctypes.byref(nIterations))

    # Reject fits that omit unreachable observations; their likelihood is not
    # comparable with complete fits from other restarts.
    if nUnreachable.value:
        ml = -np.inf

    t2 = time.time()
    #print(f'     BWPOMMC used {t2-t1:.4f} sec')
    
    #ml2 = computeLogLike(S,P,osU,osK)
    #print('ml C=',ml)
    #print('ml P=',ml2)
                    
    return ml, P, nIterations.value


def initPBigramJitter(osU, osK, S, N, P, jitterAmp=0.2, edgeFloor=1e-3, randSeed=None):
    """Bigram + jitter initialization of the transition matrix P.

    Fills P (N x N, row-major: P[i,j] is the i->j probability) from observed
    symbol-bigram statistics, splitting each symbol's transition mass across
    the states that share that symbol and adding multiplicative jitter so
    Baum-Welch can separate same-symbol states.

    State convention (matches the C BWPOMMC): S[0]==0 (start), S[1]==-1 (end).
    Structural zeros: nothing into state 0, nothing out of state 1, no 0->1.

    Candidate support is taken from the nonzero pattern of the incoming P; if
    P is all zero, every structurally-allowed edge is a candidate. The nonzero
    pattern written here becomes the support BWPOMMC starts EM from, since it
    derives its `allowed` mask from P[i] > 0 on entry.

    jitterAmp : symmetry-breaking strength (0.1-0.3 typical, must be < 2).
    edgeFloor : probability-scale floor on candidate edges so allowed-but-
                unobserved edges start nonzero and get pruned by phase 1.
    randSeed  : seed for the jitter RNG. Use a DIFFERENT seed per restart.
    """
    rng = np.random.default_rng(randSeed)
    S = np.asarray(S, dtype=np.int64)
    P = np.asarray(P, dtype=np.float64).reshape(N, N)

    maxSym = int(S.max())
    nSym = maxSym + 2
    idx = lambda s: s + 1                       # end(-1)->0, start(0)->1, k->k+1

    def allowed(i, j):
        if j == 0: return False                 # nothing into start
        if i == 1: return False                 # end has no outgoing
        if i == 0 and j == 1: return False      # no direct start->end
        return True

    # candidate mask from incoming P; all-zero P -> full connectivity
    mask = P > 0.0
    if not mask.any():
        mask = np.zeros((N, N), dtype=bool)
        for i in range(N):
            for j in range(N):
                mask[i, j] = allowed(i, j)
    else:
        for i in range(N):
            for j in range(N):
                if not allowed(i, j):
                    mask[i, j] = False

    # symbol bigram counts, weighted by copy number
    F = np.zeros((nSym, nSym))
    for seq, k in zip(osU, osK):
        toks = [0] + list(seq) + [-1]
        for a, b in zip(toks[:-1], toks[1:]):
            F[idx(a), idx(b)] += k
    rowtot = F.sum(axis=1)

    # build P row by row
    P[:] = 0.0
    for i in range(N):
        if i == 1:
            continue                            # end state: no outgoing
        a = int(S[i])

        # per-symbol candidate-target counts, to split a symbol's mass across
        # the states sharing it (preserves the symbol marginal; jitter breaks
        # the within-symbol symmetry)
        symCount = np.zeros(nSym, dtype=np.int64)
        for j in range(N):
            if mask[i, j]:
                symCount[idx(int(S[j]))] += 1

        rsum = 0.0
        for j in range(N):
            if not mask[i, j]:
                continue
            b = int(S[j])
            fprob = F[idx(a), idx(b)] / rowtot[idx(a)] if rowtot[idx(a)] > 0 else 0.0
            base = fprob / symCount[idx(b)]
            u = rng.random()
            fac = max(1.0 + jitterAmp * (u - 0.5), 1e-6)
            P[i, j] = (base + edgeFloor) * fac
            rsum += P[i, j]
        if rsum > 0.0:
            P[i, :] /= rsum

    return P
    
# Parallel version of BWPOMM, calling C function BWPOMMC from libPOMM.h 
# Inputs:
#   S, state vector
#   osInO, observed sequences
#   maxSteps, maximum number of steps for updating the transition probabilities
#   pTol, tolerance for the transition probabilities
#   nRerun, number of times the algorithm is run. 
# Returns:
#   return P, mlMax, Pc, mlSigma, ML   
#   P, computed transition matrix
#   MLmax, maximum log likelihood
#   Pc, sequence completeness of the input sequences on the model
#   stdML, standard deviation of the maximum likelihood achieved for all runs. 
#   MK, list of maximum likelihoods
def BWPOMMCParallel(
    S, osInO, Pcut=0.0, maxSteps=10000, pTol=1e-6,
    nRerun=50, bwBackend="auto", bwDevice=None, bwSeed=None,
    bwIterationsPerDispatch=50, bwMemoryBudgetBytes=None
):
    osIn = osInO.copy()
    N = len(S)
    S = np.array(S)
    osU, osK, symU = getUniqueSequences(osIn)
    
    Ps = []
    initial_Ps = []
    if not isinstance(nRerun, (int, np.integer)) or nRerun <= 0:
        raise ValueError("nRerun must be a positive integer")
    if bwSeed is None:
        now = time.time_ns()
        bwSeed = int((now ^ (now >> 32) ^ os.getpid()) & 0xFFFFFFFF)
        print(f'Baum-Welch random seed (current time): {bwSeed}')
    else:
        bwSeed = int(bwSeed)
    rng = np.random.default_rng(bwSeed)
    for irun in range(nRerun):
        # ---- bigram + jitter initialization of P -------------------------------
        # Fills P from symbol-bigram statistics and breaks same-symbol degeneracy.
        # Respects P's incoming nonzero pattern as the candidate support; pass an
        # all-zero P for full connectivity. Seeded off randSeed (independent of the
        # C RNG) so each restart gets different jitter.
        P = normP(rng.random((N, N)))
        randSeed = int(rng.integers(0, 100000))

        P = initPBigramJitter(osU, osK, S, N, P, jitterAmp=0.2, edgeFloor=1e-3,
                              randSeed=randSeed)
        initial_Ps.append(P.copy())
        Ps.append([osU,osK,S,P,pTol,maxSteps])

    backend_name = bwBackend.lower()
    if backend_name == "auto":
        backend_name = "c"
    if backend_name != "c":
        raise ValueError("C-only build: bwBackend must be 'c' or 'auto'")

    # Parallel computation of independent CPU runs.
    # LEGACY multiprocessing path: Baum-Welch, which is DEPRECATED (inference is
    # now entirely state-merging; see the 2026-07-22 changelog) and NOT reached
    # by the default NGramPOMMSearch flow.  Left on Pool intentionally.
    pool = Pool(processes=nProc)
    res = pool.map(BWPOMMCFun, Ps, chunksize=1)
    pool.close()
    pool.join()
    fitted_Ps = np.asarray([P for (_, P, _) in res])
    ML = np.asarray([ml for (ml, _, _) in res], dtype=float)
    iterations = np.asarray([it for (_, _, it) in res], dtype=int)
    print(
        f' Baum-Welch backend: C; restarts={nRerun}; iterations='
        f'{int(np.min(iterations))}-{int(np.max(iterations))}'
    )

    finite = np.isfinite(ML)

    if not finite.any():
        # Every rerun diverged: with the state(s) deleted, the model structurally
        # cannot generate some observed sequence (P(seq)=0 -> log-lik = -inf for
        # any P). Signal an invalid candidate so the search rejects this deletion.
        P = fitted_Ps[0]
        Pc, _ = computeSequenceCompleteness(S, P, osIn, osU)
        return P, -np.inf, Pc, np.nan, ML

    iid     = int(np.argmax(np.where(finite, ML, -np.inf)))   # best finite run
    P       = fitted_Ps[iid]
    Pc, Pcomp = computeSequenceCompleteness(S, P, osIn, osU)
    mlSigma = np.std(ML[finite])      # spread over successful reruns only
    mlMax   = ML[iid]
    return P, mlMax, Pc, mlSigma, ML
    

# Compute log likelihood of the seqeucens given the POMM. 
# S, states
# P, transition matrix
# osU, unique sequences
# osK, counts. 
def computeLogLike(S,P,osU,osK):
    S = np.array(S)
    N = len(S)
    llk = 0
    for kk in range(len(osU)):
        ss = list(osU[kk])
        os = [0] + ss + [-1]
        T = len(os)             # number of steps. 
        # compute alphas
        A = np.zeros((N,T))
        A[0,0] = 1.0
        for t in range(1,T):
            iid = np.where(S == os[t])[0]      # these are the states of allowed transitions. 
            for jj in iid:
                for k in range(N):
                    A[jj,t] += P[k,jj] * A[k,t-1]
        llk += np.log(A[1,T-1]+1e-100) * osK[kk]
    return llk
                        
# normalize the transition matrix. Enforce the fact that the first row is the start state, and the second row is the end state.
def normP(P, Pcut=0.0):
    N = P.shape[0]
    # Handle empty or None Pcut
    if Pcut is None or (hasattr(Pcut, '__len__') and len(Pcut) == 0):
        Pcut = 0.0
    endRow = P[1, :].copy() if N > 1 else None      # the end state is left alone
    if N > 0:
        if N > 1:
            P[0, 1] = 0  # no transition to the end state from the start state
        P[:, 0] = 0      # no transitions to the start state
    # Threshold small entries and normalize. Threshold again after the
    # normalization, since it can leave tiny entries below Pcut.
    for _ in range(2):
        P[P < Pcut] = 0
        ss = P.sum(axis=1)[:, None]
        np.divide(P, ss, out=P, where=ss > 0)
    if N > 1:
        P[1, :] = endRow
    return P
    
# given the state transition matrix, generate the observed sequences.
# S[0] and S[1] are the start and end states.
def generateSequencePOMM(S, P, nseq):
    """Generate sequences while treating each transition row as weights.

    Sampling from cumulative weights avoids ``multinomial`` rejecting rows
    whose floating-point sum is microscopically greater than one.
    """
    P = np.asarray(P, dtype=np.float64)
    N = len(S)
    if P.shape != (N, N):
        raise ValueError(f"P must have shape ({N}, {N})")
    gs = []
    for _ in range(nseq):
        ids = 0  # start state
        ss = []
        while True:
            weights = P[ids, :]
            if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
                raise ValueError(f"invalid transition weights in row {ids}")
            total = np.sum(weights, dtype=np.float64)
            if total <= 0.0:
                raise ValueError(f"transition row {ids} has no positive weight")
            cumulative = np.cumsum(weights, dtype=np.float64)
            draw = np.random.random() * total
            iid = int(np.searchsorted(cumulative, draw, side='right'))
            if iid >= N:  # defensive guard for extreme rounding
                iid = N - 1
            if iid == 1:  # end state
                break
            ss.append(S[iid])
            ids = iid
        gs.append(ss)
    return gs

# print the transition matrix in a nice form. s
def printP(P):
    print('Transition matrix:')
    N = P.shape[0]
    for i in range(N):
        ff =""
        for j in range(N):
            ff += "%5.2f "
        print(ff % tuple(P[i,:]))

# Compute the probabilities of unique sequences in the dataset given the model. 
# Input parameters:
#   S, states
#   P, transition probabilities
#   osIn, observed sequences.
#   osU, unique sequences in osIn. If empty, computed. 
# Returns osU, PU
#   osU, unique sequences
#   PU, probabilities of unique sequences.  
def getSequenceProbModel(
    S, P, osIn, osU=[], *, sequenceBackend="c", sequenceDevice=None
):
    S = np.array(S)
    N = len(S)
    if len(osU) == 0:
        osU,osK,symU = getUniqueSequences(osIn)
    if sequenceBackend.lower() != "c":
        raise ValueError("C-only build: only sequenceBackend='c' is supported")

    PU = np.zeros(len(osU))
    for kk in range(len(osU)):
        ss = np.array(osU[kk])
        os = [0] + list(ss) + [-1]
        T = len(os)             # number of steps. 
        # compute alphas
        A = np.zeros((N,T))
        A[0,0] = 1.0
        for t in range(1,T):
            iid = np.where(S == os[t])[0]      # these are the states of allowed transitions. 
            for jj in iid:
                for k in range(N):
                    A[jj,t] += P[k,jj] * A[k,t-1]
        PU[kk] = A[1,T-1]           
    return osU, PU
    
# compute the sum of the probabilities of all unique sequences given the state machine.     
# Inputs
#   S, states
#   P, transition probabilities
#   osIn, observed sequences.
#   osU, unique sequences in osIn. If empty, computed. 
# Outputs
#   Pc, sequence completeness
#   Ps, probabilities of the sequences
def computeSequenceCompleteness(
    S, P, osIn, osU=[], *, sequenceBackend="c", sequenceDevice=None
):
    S = np.array(S)
    N = len(S)
    if len(osU) == 0:
        osU,osK,symU = getUniqueSequences(osIn)
    if sequenceBackend.lower() != "c":
        raise ValueError("C-only build: only sequenceBackend='c' is supported")

    Pc = 0
    Ps = []
    for ss in osU:
        ss = np.array(ss)
        os = [0] + list(ss) + [-1]
        T = len(os)             # number of steps. 
        # compute alphas
        A = np.zeros((N,T))
        A[0,0] = 1.0
        for t in range(1,T):
            iid = np.where(S == os[t])[0]      # these are the states of allowed transitions. 
            for jj in iid:
                for k in range(N):
                    A[jj,t] += P[k,jj] * A[k,t-1]
        Pc += A[1,T-1]      # this the probability of observing this unique sequence
        Ps.append(A[1,T-1])
    return Pc, Ps
    
# compute the probability of the sequence given the model
def computeSequenceProb(ss, S, P):
    S = np.array(S)
    N = len(S)

    ss = np.array(ss)
    os = [0] + list(ss) + [-1]
    T = len(os)             # number of steps. 
    # compute alphas
    A = np.zeros((N,T))
    A[0,0] = 1.0
    for t in range(1,T):
        iid = np.where(S == os[t])[0]      # these are the states of allowed transitions. 
        for jj in iid:
            A[jj, t] = np.dot(A[:, t-1], P[:, jj])
    pS = A[1,T-1]                       # this the probability of observing this unique sequence
    return pS       

# compute the probability of the sequence given the model, the sub does not need match the ending. 
def _continuationProbabilities(S, P, seqs, stateIds):
    """Probability of each sequence when started in each state of stateIds.

    The sequences include the symbol of the starting state and need not end in
    the end state. Same values as computeSequenceProbNoEnd with a start state
    that goes to the given state only, but one backward pass serves all states.
    """
    S = np.asarray(S)
    P = np.asarray(P)
    states = {}
    for sm in {int(x) for ss in seqs for x in ss}:
        states[sm] = np.flatnonzero(S == sm)
    result = np.zeros((len(S), len(seqs)))
    for j, ss in enumerate(seqs):
        ss = [int(x) for x in ss]
        if not ss:
            result[:, j] = 1.0
            continue
        b = np.ones(len(states[ss[-1]]))
        for t in range(len(ss) - 2, -1, -1):
            b = P[np.ix_(states[ss[t]], states[ss[t + 1]])] @ b
        result[states[ss[0]], j] = b
    return result[np.asarray(stateIds, dtype=int)]


def computeSequenceProbNoEnd(ss, S, P):
    S = np.array(S)
    N = len(S)

    ss = np.array(ss)
    os = [0] + list(ss)
    T = len(os)             # number of steps. 
    # compute alphas
    A = np.zeros((N,T))
    A[0,0] = 1.0
    for t in range(1,T):
        iid = np.where(S == os[t])[0]      # these are the states of allowed transitions. 
        for jj in iid:
            A[jj, t] = np.dot(A[:, t-1], P[:, jj])
    pS = sum(A[:,T-1])                       # this the probability of observing this unique sequence
    return pS       
                        
# This function returns the number of transition sampled with transition probability P.
# The total number of sampling is N.                
def SampleTransitionCounts(P,N):    
        k = len(P)
        S = [P[0]]
        sm = P[0]
        for i in range(1,k):
            sm += P[i]
            S.append(sm)
        S = np.array(S)
        C = np.zeros(k)    
        for kk in range(N):
            iid = np.where(rand() <= S)[0][0]
            C[iid] += 1
        return C

# This function constructs Markov model 
# osIn, List of input sequences
# syms, symbols in the seuqencs     
# return P, C - counts of transitions
def ConstructMarkovModel(osIn,syms,pcut = 0.0):
    N = len(syms)+2
    C = np.zeros((N,N))    
    # go through the sequences.
    for seq in osIn:
        i = 0
        for s in seq:
            j = syms.index(s)+2
            C[i,j] += 1
            i = j
        C[i,1] += 1
    P = C.copy()    
    P = normP(P)
    C[np.where(P < pcut)] = 0
    P = normP(C)
    S = [0,-1]+syms
    S, P = removeUnreachableStates(S,P)
    return P, S, C

# create a Markov model with nSyms, with the fan out from each state maxed to nFanout. 
# the transition probabilities are equal for each transition. 
# Parameters:
#   nSyms - number of symbols
#   nFanOut - maximum number of fan out. the number of fan out can be small if some unreachable states are deleted.
#   returns S, P
def CreateMarkovModelFanout(nSyms,nFanOut):
    S = [0, -1]
    for i in range(nSyms):
        S.append(i+1)
    N = len(S)          # number of states. 
    P = np.zeros((N,N))    # transition probability. 
    # select states to be connected to the start state. 
    iid = randomSelectInd(nFanOut,nSyms)+2
    P[0,iid] = 1./len(iid) * np.ones(len(iid))
    n0 = len(iid)
    n2 = 0  # transitions to the end state
    for i in range(nSyms):
        # randomly select nFanOutStates, exclude self transitions. 
        iid = randomSelectInd(nFanOut,nSyms+1,excludeInd=i)+2
        for ind in iid:
            if ind == nSyms+2: # end state
                ind = 1
                n2 += 1
            P[i+2,ind] = 1./len(iid)
    # check if there are enough transitions to the end states. 
    while n2 < nFanOut:
        ind = int(rand() * nSyms)
        if ind == 1 or P[ind,1] > 0:
            continue
        iid = np.where(P[ind,:] > 0)[0]    
        iid2 = iid[int(rand()*len(iid))]
        P[ind,1] = P[ind,iid2]
        P[ind,iid2] = 0
        n2 += 1
    # find states that are not reached, and connect to the start state
    for i in range(nSyms):
        if sum(P[:,i+2]) == 0:
            n0 += 1
            P[0,i+2] = 1.0/n0
                
    for i in range(nSyms):
        if P[0,i+2] > 0:
            P[0,i+2] = 1.0/n0               
    # normalize. 
    P = normP(P)
    # plot
    #plotTransitionDiagram(S,P)
    return S, P

# create a POMM with nSyms, with the fan out from each state maxed to nFanout. 
# the transition probabilities are equal for each transition. 
# Parameters:
#   nSyms - number of symbols
#   nExtra - number of extra states for each symbol
#   nFanOut - maximum number of fan out. the number of fan out can be small if some unreachable states are deleted.
#   returns S, P
def CreatePOMMFanout(nSyms,nExtra,nFanOut):
    S = [0, -1]
    for i in range(nSyms):
        for j in range(nExtra+1):
            S.append(i+1)
    N = len(S)          # number of states. 
    P = np.zeros((N,N))    # transition probability. 
    # select states to be connected to the start state. 
    iid = randomSelectInd(nFanOut,N-2)+2
    P[0,iid] = 1./len(iid) * np.ones(len(iid))
    n0 = len(iid)
    n2 = 0  # transitions to the end state
    for i in range(2,N):
        # randomly select nFanOutStates, exclude self transitions. 
        iid = randomSelectInd(nFanOut,N-1,excludeInd=i-2)+2
        for ind in iid:
            if ind == N: # this should be assigned to the end state
                ind = 1
                n2 += 1
            P[i,ind] = 1./len(iid)
    # check if there are enough transitions to the end states. 
    while n2 < nFanOut:
        ind = int(rand() * nSyms)
        if ind == 1 or P[ind,1] > 0:
            continue
        iid = np.where(P[ind,:] > 0)[0]    
        iid2 = iid[int(rand()*len(iid))]
        P[ind,1] = P[ind,iid2]
        P[ind,iid2] = 0
        n2 += 1
    # find states that are not reached, and then connect to the start state
    for i in range(2,N):
        if sum(P[:,i]) == 0:
            n0 += 1
            P[0,i] = 1.0/n0
    for i in range(2,N):
        if P[0,i] > 0:
            P[0,i] = 1.0/n0             
    # normalize. 
    P = normP(P)
    # plot
    #plotTransitionDiagram(S,P)
    return S, P

# Remove states unreachable from the start state 0.
# The returned matrix is the submatrix induced by reachable states.
def _reachableStates(P, epsilon=1e-10):
    """Mask of the states that can be reached from the start state."""
    rows, cols = np.nonzero(P > epsilon)
    return _reachableFromEdges(P.shape[0], rows, cols)


def _reachableFromEdges(n, rows, cols):
    reachable = np.zeros(n, dtype=bool)
    reachable[0] = True
    frontier = reachable.copy()
    while frontier.any():
        new = np.zeros_like(reachable)
        new[cols[frontier[rows]]] = True
        frontier = new & ~reachable
        reachable |= frontier
    return reachable


def removeUnreachableStates(SIn, PIn, epsilon=1e-10, returniid=False):
    P = PIn.copy()
    N0 = len(SIn)

    if N0 == 0:
        raise ValueError("SIn must be non-empty")
    if P.shape != (N0, N0):
        raise ValueError("P must have shape (len(SIn), len(SIn))")
    mask = _reachableStates(P, epsilon)
    iid = [int(i) for i in np.flatnonzero(mask)]
    unreachable = set(range(N0)) - set(iid)

    # Transfer probability mass going to unreachable states to end state (1)
    if unreachable and N0 > 1 and mask[1]:
        lossy = mask & (P[:, ~mask] != 0).any(axis=1)
        for i in np.flatnonzero(lossy):
            lost_mass = sum(P[i, j] for j in unreachable)
            if lost_mass > epsilon:
                P[i, 1] += lost_mass

    S = [SIn[ii] for ii in iid]
    P2 = P[np.ix_(iid, iid)].copy()
    if not returniid:
        return S, P2
    return S, P2, iid

        
# detete connections with small transition probabilities.   
def deleteTransitionSmallProb(SIn,PIn,Pcut = 0.001, iRemoveUnreachableState = 1):
    P = PIn.copy()
    S = SIn.copy()
    Pend = P[:,1].copy()
    P[np.where(PIn < Pcut)] = 0
    P[:,1] = Pend # preserve transitions to the end state
    P = normP(P)
    if iRemoveUnreachableState == 1:
        S,P = removeUnreachableStates(S,P)
    return S,P      

# convert sequences into numerical sequences with syms from 1 - n, where n is the number of symbols.
# parameters:
#   seqsIn      input sequences, array of arrays
#   symsIn      symbols in the input sequences, array
# returns:
#   seqs        numerical sequences
#   syms        numerical syms corresponding to symsIn, basically the numerical order of a symbol in symsIn
def convertToNumericalSequences(seqsIn,symsIn):
    nsyms = len(symsIn)
    seqs = []
    for sq in seqsIn:
        ssq = []
        for ss in sq:
            ssq.append(symsIn.index(ss)+1)
        seqs.append(ssq)
    syms = range(1,nsyms+1)
    return seqs,syms        

# Get non-repeat sequences in numberical form read for analysis from strings. 
#   Inputs
#       seqs, sequences
#       syllableLabels, labels of syllables in the sequences
#   returns 
#       osIn, numerical sequences generated
#       repeatNumSeqs, repeat numbers of each syllable in the sequence. 
#       Syms, Syms2, dictionary for convergting syms to numerics and vice versa. 
def getNumericalSequencesNonRepeat(seqs,syllableLabels):
    
    Syms = {}
    Syms2 = {}
    for i in range(len(syllableLabels)):
        sym = syllableLabels[i]
        Syms[sym] = i+1
        Syms2[i+1] = sym

    osIn = []
    repeatNumSeqs = []  # number of times each syllable is repeated. 
    for sq in seqs:
        ss = []
        rs = []
        iid0 = -1
        rn = 1
        for lb in sq:
            iid = Syms[lb]
            if iid != iid0:
                ss += [iid]
                if len(ss) > 1:
                    rs += [rn]
                iid0 = iid
                rn = 1
            else:
                rn += 1 
        rs += [rn]      
        #print(sq)
        #print(ss)
        #print(rs)
        osIn.append(ss)
        repeatNumSeqs.append(rs)
    

    return osIn, repeatNumSeqs, Syms, Syms2     
    
# get numerical sequences with no repeats from symbol sequences seqs
# if a symbol 'A' is repeated n times, and n>1, a new symbol is created 'A_n'
# otherwise use 'A'. 
# Inputs:
#   seqs - symbol sequences
# Returns
#   numericSeqs         - numerical sequence, contains no repeats
#   syllableLabels      - syllable labels, symbols such as 'A_3' denotes AAA.
#   Syms                - dictionary for converting symbols to numerics
#   Syms2               - dictionary for converting numerics to symbols.
def getNumericalSequencesNonRepeatCreateSyllableLabels(seqs):

    # First pass: collapse each run of a repeated symbol into a compound
    # label 'sym_n', and collect the set of distinct compound labels.
    compoundSeqs = []
    uniqueSymbols = set()
    for sq in seqs:
        cs = []
        if len(sq) == 0:
            compoundSeqs.append(cs)
            continue
        prev = sq[0]
        rn = 1
        for lb in sq[1:]:
            if lb == prev:
                rn += 1
            else:
                if rn > 1:
                    sym = f"{prev}_{rn}"
                else:
                    sym = prev 
                cs.append(sym)
                uniqueSymbols.add(sym)
                prev = lb
                rn = 1
        if rn > 1:
            sym = f"{prev}_{rn}"          # flush the final run
        else:
            sym = prev 
        cs.append(sym)
        uniqueSymbols.add(sym)
        compoundSeqs.append(cs)

    # Deterministic ordering: sort by (base symbol, repeat count) so that
    # 'a_2' precedes 'a_10' (lexicographic sort would not).
    def sortKey(s):
        base, separator, count = s.rpartition("_")
        if separator and count.isdigit():
            return (base, 1, int(count))
        return (s, 0, 0)    
        
    # 1-indexed numbering, consistent with the reference function.
    Syms = {}
    Syms2 = {}
    syllableLabels = sorted(uniqueSymbols, key=sortKey)
    for i, sym in enumerate(syllableLabels):
        Syms[sym] = i + 1
        Syms2[i + 1] = sym

    # Second pass: map compound labels to integers.
    numericSeqs = []
    for cs in compoundSeqs:
        numericSeqs.append([Syms[sym] for sym in cs])

    return numericSeqs, syllableLabels, Syms, Syms2
        
        
# plot the transition matrix diagram using Graphviz. 
# S, symbols associated with the states. 
# P, transition matrix. 
# Pcut, do not plot if the transition probability is below Pcut. 
# filenameDot, filenamePS, filenames for storing the dot file and the ps file. 
def plotTransitionDiagram(S,P0,Pcut=0.01,filenameDot='temp.dot',filenamePDF='temp.pdf',removeUnreachable=False,markedStates=[],labelStates=0,extraStateMarks={}):
    fp=open(filenameDot,'w')
    fp.write('digraph G {\n')
    fp.write('size="8,8";\n');
    fp.write('rankdir=LR;\n')
    fp.write('ranksep=0.8; \n')
    if Pcut > 0:
        S,P = deleteTransitionSmallProb(S,P0,Pcut = Pcut)
    else:
        P = P0  
    N = len(S)
    
    # find duplicate states
    SU = np.unique(S[2:])
    multipleStates = []
    for ss in SU:
        kk = 0
        for s2 in S[2:]:
            if ss == s2:
                kk += 1
        if kk > 1:  
            multipleStates.append(ss)       
    
    # plot the states
    for i in range(N):      
        if i==1:
            continue    
        sym = S[i]
        if sym in multipleStates:
            cl = 'red'
        else:
            cl = 'black'
        if labelStates == 1:
            symbol = str(i)+':'+str(sym)    
        else:
            symbol= str(sym)
        if len(extraStateMarks) > 0 and i > 1:
            symbol += ':'+extraStateMarks[i]
        if P[i,1] > 0 and (S[i] in markedStates):   # non-Markovian end state
            fp.write('%d [label="%s",style=filled,color="0.9 0.5 0.5",fontcolor=%s];\n' %(i,symbol,cl))
        elif P[i,1] > 0:    # the state transitions to the end state    
            fp.write('%d [label="%s",style=filled,color="0.5 0.5 0.9",fontcolor=%s];\n' % (i,symbol,cl))
        elif i==0: # start state
            fp.write('%d [label="&alpha;",style=filled,color="0.9 0.9 0.9",fontcolor=%s];\n' %(i,cl))
        elif S[i] in markedStates:
            fp.write('%d [label="%s",style=filled,color="0.9 0.5 0.9",fontcolor=%s];\n' %(i,symbol,cl))
        else:
            fp.write('%d [label="%s",fontcolor=%s];\n' %(i,symbol,cl))
                

    # get the edge list 
    edgeLists = []
    edgeProb = []
    for i in range(N):
        for j in range(2,N):
            if P[i,j] > 0:
                if P[i,j] >= 0.5:
                    cl='red'
                    pw=2
                elif P[i,j] >=0.1:
                    cl='green'
                    pw=1.5
                else:
                    cl='gray'
                    pw=1
                edgeLists.append([i,j,cl,pw])
                edgeProb.append(P[i,j])
    
                
    # sort the edges
    iid = np.argsort(edgeProb)
    for i in iid:
        ii,jj,cl,pw = edgeLists[i]
        p = edgeProb[i] 
        fp.write('%d -> %d [arrowhead=normal, arrowsize=%0.2g, penwidth=%0.2g, color="%s"];\n' %(ii,jj,pw,pw,cl))


    fp.write('}\n')
    fp.close()
    
    # save graph files. 
    command = ['dot', '-Tpdf', filenameDot, '-o', filenamePDF]      # this is for linux
    call(command)
        
                
# plot the transition matrix diagram using Graphviz. 
# S, symbols associated with the states. 
# P, transition matrix. 
# Pcut, do not plot if the transition probability is below Pcut. 
# filenameDot, filenamePS, filenames for storing the dot file and the ps file. 
def plotTransitionDiagramOld(S,P,Pcut=0.01,filenameDot='temp.dot',filenamePS='temp.ps',removeUnreachable=False,markedStates=[],labelStates=0):
    fp=open(filenameDot,'w')
    fp.write('digraph G {\n')
    fp.write('size="4,4";\n');
    fp.write('node [height=0.02, width=0.01, fixedsize=true]; \n');
    S,P = deleteTransitionSmallProb(S,P,Pcut = 0.01)
        
    N = len(S)
    for i in range(N):
        if i==1: 
            continue    # do not plot the end state.
        sym = S[i]
        Pout = P[i,:]
        ss = sum(Pout)
        if ss > 0:
            Pout /= ss
        
        for j in range(N):
            if Pout[j] == 0 or j == 1:
                continue
            fp.write('%d -> %d [label=" %.2g", arrowsize=1.5,arrowhead=normal];\n' %(i,j,Pout[j]))

        if labelStates == 1:
            symbol = str(i)+':'+str(sym)    
        else:
            symbol= str(sym)
        if Pout[1] > 0 and (S[i] in markedStates):  # non-Markovian end state
            fp.write('%d [label="%s",style=filled,color="0.9 0.5 0.5"];\n' %(i,symbol))
        elif Pout[1] > 0:   # the state transitions to the end state    
            fp.write('%d [label="%s",style=filled,color="0.5 0.5 0.9"];\n' % (i,symbol))
        elif i==0: # start state
            fp.write('%d [label="a",fontname="Symbol",style=filled,color="0.9 0.9 0.9"];\n' %(i))
        elif S[i] in markedStates:
            fp.write('%d [label="%s",style=filled,color="0.9 0.5 0.9"];\n' %(i,symbol))
        else:
            fp.write('%d [label="%s"];\n' %(i,symbol))

    fp.write('}\n')
    fp.close()
    
    # save graph files. 
    #command = ['open', '-a', 'Graphviz', filenameDot] # this is for Mac
    #call(command)
    command = ['dot', '-Tps', filenameDot, '-o', filenamePS]        # this is for linux
    call(command)

# plot sequence completeness in a nice way. 
def plotSequenceCompleteness(PCs,ylimMax=-1,xlimlow=0, width=0.02, ticks = [0,0.5,1]):
    plt.xlim([-width,1+width])
    cc,bb = np.histogram(PCs,bins=30)
    plt.bar(bb[:-1],cc,width=width,color='gray')
    plt.axis('off')
    plt.plot([xlimlow,1],[0,0],color='gray')
    if ylimMax != -1:
        plt.ylim([-0.01*ylimMax,ylimMax])
    ylim = plt.ylim()
    for tt in ticks:
        tlen = -ylim[1] * 0.01
        plt.plot([tt,tt],[0,tlen],color='gray')
        plt.text(tt,-0.05*ylim[1],str(tt),horizontalalignment='center')

# plot sequence completeness in a nice way. 
def plotRepeatNumberDistribution(RepeatNums,rrmax=0, ylimMax=-1,width=0.2,syllableLabel=''):
    if rrmax == 0:
        rrmax = max(RepeatNums)
    bbins = [0.5]
    for ii in range(1,rrmax+1):
        bbins.append(ii+0.5)
    plt.xlim([0,rrmax+1])
    cc,bb = np.histogram(RepeatNums,bins=bbins)
    plt.bar(bb[:-1]+0.5,cc,width=width,color='gray')
    plt.axis('off')
    plt.plot([0,rrmax+1],[0,0],color='gray')
    if ylimMax != -1:
        plt.ylim([-0.01*ylimMax,ylimMax])
    ylim = plt.ylim()
    ticks = range(rrmax+1)
    for tt in ticks:
        tlen = -ylim[1] * 0.01
        plt.plot([tt,tt],[0,tlen],color='gray')
        plt.text(tt,-0.1*ylim[1],str(tt),horizontalalignment='center')
        plt.text(0.5,ylim[1] * 0.8, syllableLabel)


# randomly select nind out of ntot
# excludeInd != -1, exclude this index. 
def randomSelectInd(nind, ntot, excludeInd = -1):
    iid = np.array([]).astype(int)
    for j in range(nind):
        while 1:
            ind = int(rand() * ntot)
            if ind == excludeInd:
                continue
            if (len(np.where(iid == ind)[0]) == 0):
                iid = np.append(iid,ind)
                break
    return iid  

# merge states, keep the state vector structure but change the transition probability matrix
# merge state ii to jj. The list is given in mergeInds
# NOTE: merge is order dependent! Do not merge into empty state (1,2), (3,1) would be wrong because 1 is empty after (1,2). 
# keep the connections, recalcuate the transition proabilities. 
# returns updated transition probabilties. 
def MergeStates(S,P,mergeInds):
    P = normP(P)
    P2 = P.copy()
    for (ii,jj) in mergeInds:
        print('Merging state ',ii,' to ',jj)
        # all ins are merged.
        P2[:,jj] = P2[:,jj]+P2[:,ii]
        # all outs are merged. 
        P2[jj,:] = P2[jj,:]+P2[ii,:]
        # disconnect state ii
        P2[:,ii] = 0
        P2[ii,:] = 0
    P2 = normP(P2)
    return P2

# remove unique sequences with probability smaller than pCut. 
def RemoveRareSequences(osIn, pCut = 0.001):
    print('Deleting sequences with probabilty smaller than ',pCut)
    osU, osK, symU = getUniqueSequences(osIn)
    osK = np.asarray(osK, dtype=np.float64)
    osP = osK / np.sum(osK)    
    
    iid = np.where(osP < pCut)[0]
    osUDelete = [list(osU[ii]) for ii in iid]
    osOut = []
    for ss in osIn:
        if ss not in osUDelete:
            osOut.append(ss)
    print('Out of ',len(osIn),' sequences, deleted ',len(osIn) - len(osOut), ' sequences. Sequences remain ',len(osOut))
    return osOut
    

# get the step probability distribution.        
# Inputs:
#   osT, sequences, symbols are numerical 1 to nSym
#   nSym, number of sylmols 
#   nStep, number of steps for computing the probabilities. 
# Return
#   PSteps, nStep x (nSym+1) matrix. PSteps[:,0] is the probability of ending at the steps. 
def getStepProbability(osT, nSym, nSteps):
    PSteps = np.zeros((nSteps, nSym + 1))

    for ss in osT:
        L = min(len(ss), nSteps)

        for istep in range(L):
            PSteps[istep, ss[istep]] += 1

        if L < nSteps:
            PSteps[L, 0] += 1

    for ii in range(nSteps):
        ssm = np.sum(PSteps[ii, :])
        if ssm > 0:
            PSteps[ii, :] /= ssm
        else:
            PSteps[ii, 0] = 1.0

    return PSteps

# blance load on multiple process, returns arrar of number of computations each process should handle. 
# usefule wen nStask is not multiples of nProc
# Inputs:
#   nTot - total number of tasks
#   nProc - number of processors
#  reurns
#   NS - list of length nProc, number of tasks assinged to each processor
def computeNumTasksProc(nTot, nProc = nProc):
    nS = int(nTot/nProc)
    nR = nTot - nS * nProc
    NS = [nS for ii in range(nProc)]
    for ii in range(nR):
        NS[ii] += 1
    return NS

# getSequenceCompletenessSampleToSample(osRef, osIn)    
# Compute sequence completeness comparing samples
# Inputs:
#   osRef - reference sequences
#   osIn  - sequences to be compared
# Returns:
#   Pc - sequence completeness
def getSequenceCompletenessSampleToSample(osRef, osIn):

    osUR, osKR, symUR = getUniqueSequences(osRef)
    osKR = np.asarray(osKR, dtype=np.float64)
    PR = osKR / np.sum(osKR)
    
    osU,osK,symU = getUniqueSequences(osIn)
    Pc = 0
    for ss in osU:
        iid = -1
        for ii in range(len(osUR)):
            if list(ss) == list(osUR[ii]):
                Pc += PR[ii]
                break
    return Pc
            
# plotSequenceLengthDistribution(seqs,fn='')
# Plot sequence length distribution and save to fn.         
def plotSequenceLengthDistribution(seqs,fn=''):

    # analyze the length of sequences
    LL = []
    for ss in seqs:
        LL.append(len(ss))
    mmax = max(LL)
    Bins = [0.5]
    for ii in range(mmax):
        Bins.append(ii+0.5)
    yy,xx = np.histogram(LL,bins=Bins)
    xx = (xx[1:] +xx[:-1])/2
    plt.figure()
    plt.bar(xx,yy,color='gray')
    plt.xlabel('Seq Length')
    plt.ylabel('Counts')
    if fn != '' and is_mac:
        print('Saving figure to ',fn)
        plt.savefig(fn)     
        os.system(f'open {fn}')
    else:
        plt.show()
    
# plotProbDistribution(Ps,ylimMax=-1,xlimlow=0, width=0.02, xticks = [0,0.2,0.4,0.6,0.8,1],yticks = []) 
# plot sequence completeness in a nice way. 
def plotProbDistribution(Ps,ylimMax=-1,xlimlow=0, width=0.02, xticks = [0,0.2,0.4,0.6,0.8,1],yticks = []):
    cc,bb = np.histogram(Ps,bins=20)
    plt.bar(bb[:-1],cc,width=width,color='gray')
    plt.axis('off')
    plt.plot([xlimlow,1],[0,0],color='k')
    if ylimMax != -1:
        plt.ylim([-0.01*ylimMax,ylimMax])
        plt.plot([0,0],[0,ylimMax],color='k')
    ylim = plt.ylim()
    for tt in xticks:
        tlen = -ylim[1] * 0.01
        plt.plot([tt,tt],[0,tlen],color='k')
        plt.text(tt,-0.05*ylim[1],str(tt),horizontalalignment='center')
    for tt in yticks:
        tlen = 0.005
        plt.plot([-tlen,0],[tt,tt],color='k')
        plt.text(-tlen-0.01,tt,str(tt),horizontalalignment='right',verticalalignment='center')
    txt='median P= {P:.2f}'
    plt.text(0.5,ylim[1]/2,txt.format(P = np.median(Ps)))
    
# plot two POMM models in a way such that the corresponding states occupy the same positions. 
# parameteres:
#   S1, P1, Syms21 - POMM 1, state vector, transition probabilities, Syms2
#   S2, P2, Syms22 - POMM 2
#   StateCorres - disctionary of state correspondence from POMM 2 to POMM 1. 
#   filename - filename of the file created. 
def plotTwoPOMMsStateCorrespondences(S1In,P1In,Syms21,S2In,P2In,Syms22,StateCorres21,filename, iRemoveUnreachableState=1):
    
    
    S1,P1 = deleteTransitionSmallProb(S1In,P1In,iRemoveUnreachableState = iRemoveUnreachableState)
    S2,P2 = deleteTransitionSmallProb(S2In,P2In,iRemoveUnreachableState = iRemoveUnreachableState)
    
    # check consistency
    print('Checking consistency of state correspondence...')

    keys = np.array(list(StateCorres21.keys()))
    vals = np.array([StateCorres21[k] for k in keys])

    # A Python dict cannot actually contain duplicate keys, so this is mostly redundant.
    for ii in np.unique(keys):
        if np.sum(keys == ii) > 1:
            print('ERROR in plotTwoPOMMsStateCorrespondences: Duplicating state indices in StateCorres. Exit.')
            exit(1)

    for ii in np.unique(vals):
        if np.sum(vals == ii) > 1:
            print('ERROR in plotTwoPOMMsStateCorrespondences: Duplicating target state indices in StateCorres. Exit.')
            exit(1)    
        
    labelStates = 0 # if state labels needed set to 1. 
    
    # create .dot file. 
    fp=open('temp.dot','w')
    fp.write('digraph G {\n')
    fp.write('size="8,4";\n');
    fp.write('rankdir=LR;\n')
    fp.write('ranksep=0.8; \n')
    
    # states in POMM1 that also appear in POMM2
    POMM1InPOMM2 = []
    POMM2InPOMM1 = []
    StateCorres12 = {}
    for s2 in StateCorres21.keys():
        s1 = StateCorres21[s2]  # corresponding state in POMM1.
        POMM1InPOMM2.append(s1) 
        POMM2InPOMM1.append(s2)
        StateCorres12[s1] = s2  # look up table from POMM1 to POMM2. 
        
    for jL in range(2): # go through laying out the graph, first POMM2 then POMM1. So that POMM2 is at the bottom after rendering.

        if jL == 0: # This case is POMM2. 
            print('Laying out POMM2 ...')
            stateOffSet = 0
            S = S2
            P = P2
            Syms2 = Syms22
                
        else:       # This case is POMM1.
            print('Laying out POMM1 ...')
            stateOffSet = len(S1)+len(S2)
            S = S1
            P = P1
            Syms2 = Syms21

        # get the syllables with multiple states
        symsMulti = []  
        SU = np.unique(S[2:])
        for ss in SU:
            kk = 0
            for ss2 in S[2:]:
                if ss == ss2:
                    kk += 1
            if kk > 1:
                sym = Syms2[ss]
                symsMulti.append(sym)
            
        print('syllables in multiple states: ',symsMulti)   
                                    
        # set states in S1. 
        IDs1 = {}   # record ids of the states
        iid = 0
        for ii in range(len(S1)):
            if ii == 1: # end state
                continue
            II = iid + stateOffSet  
            IDs1[ii] = II
            iid += 1
                        
            if ii == 0: # start state
                fp.write('%d [label="a",fontname="Symbol",fontsize=25,style=filled,color="0.9 0.9 0.9",fontcolor="black"];\n' %(II))
                continue
        
            sym = Syms21[S1[ii]]
            if sym in symsMulti:
                cl = 'red'
            else:
                cl = 'black'
                    
            if labelStates == 1:
                symbol = str(i)+':'+str(sym)    
            else:
                symbol= str(sym)
                
            if jL == 0:
                if ii in POMM1InPOMM2:
                    s2 = StateCorres12[ii]
                    if P2[s2,1] > 0:    # the state transitions to the end state    
                        fp.write('%d [label="%s",fontsize=25,  style=filled,color="0.5 0.5 0.9",fontcolor=%s];\n' % (II,symbol,cl))
                    else:
                        fp.write('%d [label="%s",fontsize=25, fontcolor=%s];\n' %(II,symbol,cl))        
                else:   # make the state invisible
                    fp.write('%d [label="%s",style=invis];\n' %(II,symbol))             
            else:
                if P1[ii,1] > 0:    # the state transitions to the end state    
                    fp.write('%d [label="%s",fontsize=25,  style=filled,color="0.5 0.5 0.9",fontcolor=%s];\n' % (II,symbol,cl))
                else:
                    fp.write('%d [label="%s",fontsize=25, fontcolor=%s];\n' %(II,symbol,cl))

        # set states in S2. 
        IDs2 = {}
        for ii in range(len(S2)):
            if ii == 1: # end state
                continue
            if ii == 0: # start state
                s1 = IDs1[0]
                IDs2[0] = s1    # point to the state state of POMM1 
                continue
                
            if ii in POMM2InPOMM1:  # this state is already created             
                s1 = StateCorres21[ii]
                II = IDs1[s1]
                IDs2[ii] = II
                continue
            
            # the state is not in POMM1 
            II = iid + stateOffSet  
            IDs2[ii] = II
            iid += 1
                            
            sym = Syms22[S2[ii]]
            
            if sym in symsMulti:
                cl = 'red'
            else:
                cl = 'black'    

            if labelStates == 1:
                symbol = str(i)+':'+str(sym)    
            else:
                symbol= str(sym)

            if jL == 0:
                if P2[ii,1] > 0:    # the state transitions to the end state    
                    fp.write('%d [label="%s",fontsize=25,  style=filled,color="0.5 0.5 0.9",fontcolor=%s];\n' % (II,symbol,cl))
                else:
                    fp.write('%d [label="%s",fontsize=25, fontcolor=%s];\n' %(II,symbol,cl))    
            else:   
                # make the state invisible
                fp.write('%d [label="%s",style=invis];\n' %(II,symbol))             

        # plot edges
        pwR = 2         # line witdth
        pwG = 1.5
        pwB = 1
        
        # plot the edges of POMM1 and POMM2
        
        for iL in range(2):
            if iL == 0:
                S = S1
                P = P1
                IDs = IDs1
            else:
                S = S2
                P = P2
                IDs = IDs2

            edgeLists = []
            edgeProb = []
            for ii in range(len(S)):
                if ii == 1:
                    continue
                if ii > 0 and ii not in IDs.keys(): # dropped syllable
                    continue
                II1 = IDs[ii]
                for jj in range(2,len(S)):
                    if jj not in IDs.keys():    # dropped syllable
                        continue
                    II2 = IDs[jj]
                    if P[ii,jj] > 0:
                        if P[ii,jj] >= 0.5:
                            cl='red'
                            pw=pwR
                        elif P[ii,jj] >=0.1:
                            cl='green'
                            pw=pwG
                        else:
                            pw=pwB
                            cl='gray'
                        edgeLists.append([II1,II2,cl,pw])
                        edgeProb.append(P[ii,jj])
                
            # sort the edges
            iid = np.argsort(edgeProb)
            for kk in iid:
                II1,II2,cl,pw = edgeLists[kk]
                p = edgeProb[kk]    
                if (jL == 0 and iL == 0) or (jL == 1 and iL == 1): # make edges invisible
                    fp.write('%d -> %d [style=invis];\n' %(II1,II2))    
                else:   
                    fp.write('%d -> %d [arrowhead=normal, arrowsize=%0.2g, penwidth=%0.2g, color="%s"];\n' %(II1,II2,pw,pw,cl))

    fp.write('}\n')
    fp.close()

    # save graph files. 
    filenamePS = filename + '.ps'
    command = ['dot', '-Tps', 'temp.dot', '-o', filenamePS]     # this is for linux
    call(command)


# break up the sequences according to syllables in motifSyllabels. 
# returns a dictionnary of motif sequences motifSeqs
def breakupSequencesIntoMotifSeqs(seqs,motifSyllabels):
    motifSeqs = {}
    motifSeqs['motifSyllabels'] = motifSyllabels
    for sym in motifSyllabels:
        motifSeqs[sym] = []
    
    for seq in seqs:
        ii = 0
        ss = seq.copy()
        ss.append('-1')
        for jj in range(len(ss)):
            if (ss[jj] == '-1' or ss[jj] in motifSyllabels) and jj > ii:
                motifSeqs[ss[ii]].append(ss[ii:jj])
                ii = jj                     
    return motifSeqs

# get syllables that start. These are part of the motif syllables.  
def getStartingSyllables(seqs):
    ssyms = []
    for seq in seqs:
        if seq[0] not in ssyms:
            ssyms.append(seq[0])
    return ssyms    

# get the syllabel labels.  
def getLabels(seqs):
    labels = []
    for seq in seqs:
        for ss in seq:
            if ss not in labels:
                labels.append(ss)
    return labels
        

# connstruct POMMs for each motif sequences.    
def constructPOMMsMotifSeqs(motifSeqs,pValue=0.05,nSample=10000):
    
    motifPOMMs = {}
    motifPOMMs['motifLabels'] = motifSeqs['motifLabels']
    for sym in motifSeqs['motifLabels']:
        motifPOMMs[sym] = {}
        print('\nConstructing POMM for the motif sequences label = ',sym)
        
        seqs  = motifSeqs[sym]
        labels = getLabels(seqs)
        print(' For label sym=',sym,' sequences are:')
        for seq in seqs:
            ss = ''
            for sss in seq:
                ss += str(sss)+' '
            print(ss,' ',end="")
        print(' ')
        
        osIn, repeatNumSeqs, symsNumeric, _ = getNumericalSequencesNonRepeat(seqs,labels)       
        Syms2 = {}
        Syms2R = {}
        symsNumeric = list(symsNumeric)
        for ii in range(len(symsNumeric)):
            Syms2[symsNumeric[ii]] = labels[ii]
            Syms2R[labels[ii]] = symsNumeric[ii]
        motifPOMMs[sym]['Syms2'] = Syms2
        motifPOMMs[sym]['Syms2R'] = Syms2R
        #get the POMM. 
        S2, P, pv, PBs, PbT = NGramPOMMSearch(
            osIn,
            pValue=pValue,
            nSample=nSample,
        )
        
        S = [0,-1]
        for ss in S2[2:]:
            S.append(Syms2[ss])             
        motifPOMMs[sym]['S'] = S
        motifPOMMs[sym]['P'] = P
    return motifPOMMs       

def printSeq(seq):
    ssq = ''
    for ss in seq:
        ssq += ' '+str(ss)
    print(ssq)  

def printSequences(osIn, Syms2):
    kk = 0
    for seq in osIn:
        ssq = ''
        for ss in seq:
            ssq += ' '+Syms2[ss]
        print(ssq)      
        kk += 1
        if kk % 10 == 0:
            print(' ')
        

# get the POMM with the motif sequences.        
def getMotifPOMM(osIn,motifSyllabels,pValue=pValue,nSample=10000):
    print('\nGetting motif sequences ...')
    motifSeqs = []
    motifSeqsCollect = []
    for seq in osIn:
        ii = 0
        ss = seq.copy()
        ss.append(-1)
        mseq = []
        mseqCollect = []
        for jj in range(len(ss)):
            if (ss[jj] == -1 or ss[jj] in motifSyllabels) and jj > ii:
                mseq.append(ss[ii])
                mseqCollect.append(ss[ii:jj])   
                printSeq(ss[ii:jj])             
                ii = jj 
        motifSeqs.append(mseq)
        motifSeqsCollect.append(mseqCollect)

    # make thse motif sequences consecutive.    
    #osInM, symsM = convertToNumericalSequences(motifSeqs,motifSyllabels)
    osInM, repeatNumSeqs, symsNumericM, _ = getNumericalSequencesNonRepeat(motifSeqs,motifSyllabels)
    print('Using N-gram method to get the motif level POMM...')

    S, Pm, pv, PBs, PbT = NGramPOMMSearch(
        osInM,
        pValue=pValue,
        nSample=nSample,
    )
        
    Sm = [0,-1]
    for ss in S[2:]:
        Sm.append(motifSyllabels[ss-1])
    return Sm, Pm, motifSeqs, motifSeqsCollect
        
# construct POMM by breaking the sequences into motifs then recombination. 
# Inputs:
#   osIn - sequences non-repeat, numerical sequences
#   motifSyllabels - starting syllables for motifs, including the start syllables from the sequences. 
#   nRerun,pValue,nSample - the usual parameters. 
# Returns S, P, pv, PBs, PbT
#   S - state vector
#   P - transition probabilities.   
#   pv - pValue
#   PBs - sampled Pb
#   PbT - Pb of the original seqeuences. 
def MinPOMMmotif(osIn,motifSyllabels,nRerun=50,pValue=pValue,nSample=10000):

    startSyms = getStartingSyllables(osIn)
    motifSyllabels = list(np.unique(motifSyllabels + startSyms))

    Sm, Pm, motifSeqs, motifSeqsCollect = getMotifPOMM(osIn,motifSyllabels,pValue=pValue,nSample=nSample)
    print('Motif level POMM Sm=',Sm)
        
    # get the motif sequences. 
    mSeqs = {}
    mLabels = [ii for ii in range(2,len(Sm))]
    mSeqs['motifLabels'] = mLabels
    for ss in mLabels:
        mSeqs[ss] = []
    
    for ii in range(len(motifSeqs)):
        seq = motifSeqs[ii]
        stateSeq, prob = computeMostProbableStateSequence(Sm,Pm,seq)
        for jj in range(len(stateSeq)):
            ss = stateSeq[jj]
            mSeqs[ss].append(motifSeqsCollect[ii][jj])

    # construct motif sequences.        
    motifPOMMs = constructPOMMsMotifSeqs(mSeqs,pValue=pValue,nSample=nSample)

    S = []
    for ii in range(2,len(Sm)):
        SS = motifPOMMs[ii]['S']
        S += SS[2:]
    S = list(np.sort(S))
    S = [0,-1] + S
    print('After merging motif POMMs S=',S) 

    # simplify by deleting states       
    res = MinPOMMSimpDeleteStates(S,osIn,nRerun=nRerun,nSample=nSample)  
    if res != None:
        S, P, pv, PBs, PbT, Pc = res               
        print('After state deletion pv=',pv)
    
    return S, P,  pv, PBs, PbT
                
        
"""

Models used for testing. 
Returns SO, PO

iModel values:
    1, two state for each symbol, example used in the paper. 
    2, Markov model. 
    3, probability dependent POMM ACD, ACE (less probable), BCD (less probable), BCE, for Fig.1
    4, Markov model corresponding to the iModel=1, the example in the paper. 
    5, Linear POMM. 

"""     

def getTestModel(iModel = 1):

    
    if iModel == 1:
        # state vector
        SS = [0,-1,'A','B','C','C','A','D','E']
        N = len(SS)
        # convert to numberic symbols. 
        Syms = {'A':1,'B':2,'C':3,'D':4,'E':5}
        Syms2 = {1:'A',2:'B',3:'C',4:'D',5:'E'}
        # state transition probabilities
        PO = np.zeros((N,N))
        PO[0,2] = 0.5
        PO[0,3] = 0.5
        PO[2,4] = 0.8
        PO[2,1] = 0.2
        PO[3,5] = 0.5
        PO[3,6] = 0.5
        PO[4,7] = 0.9
        PO[4,8] = 0.1       
        PO[5,7] = 0.2
        PO[5,8] = 0.8
        PO[6,8] = 0.5
        PO[6,1] = 0.5
        PO[7,1] = 1.0
        PO[8,1] = 1.0   
    elif iModel == 2:
        # state vector
        SS = [0,-1,'A','B','C']
        N = len(SS)
        # convert to numberic symbols. 
        Syms = {'A':1,'B':2,'C':3}
        Syms2 = {1:'A',2:'B',3:'C'}
        # state transition probabilities
        PO = np.zeros((N,N))
        PO[0,2] = 0.5
        PO[0,3] = 0.5
        PO[2,3] = 1.0/3
        PO[2,4] = 1.0/3
        PO[2,1] = 1.0/3
        PO[3,2] = 0.5
        PO[3,1] = 0.5
        PO[4,3] = 0.5
        PO[4,1] = 0.5
    elif iModel == 3:
                
        # state vector
        SS = [0,-1,'A','B','C','C','D','E']
        N = len(SS)
        # convert to numberic symbols. 
        Syms = {'A':1,'B':2,'C':3,'D':4,'E':5}
        Syms2 = {1:'A',2:'B',3:'C',4:'D',5:'E'}
        # state transition probabilities
        PO = np.zeros((N,N))
        PO[0,2] = 0.5
        PO[0,3] = 0.5
        PO[2,4] = 1
        PO[3,5] = 1
        PO[4,6] = 0.8
        PO[4,7] = 1 - PO[4,6]
        PO[5,6] = 0.2
        PO[5,7] = 1 - PO[5,6]
        PO[6,1] = 1
        PO[7,1] = 1 
    elif iModel == 4:
        # state vector
        SS = [0,-1,'A','B','C','D','E']
        N = len(SS)
        # convert to numberic symbols. 
        Syms = {'A':1,'B':2,'C':3,'D':4,'E':5}
        Syms2 = {1:'A',2:'B',3:'C',4:'D',5:'E'}
        # state transition probabilities
        PO = np.zeros((N,N))
        PO[0,2] = 0.5
        PO[0,3] = 0.5
        PO[2,4] = 0.53
        PO[2,6] = 0.17
        PO[2,1] = 0.3
        PO[3,2] = 0.5
        PO[3,4] = 0.5
        PO[4,6] = 0.37
        PO[4,5] = 0.63
        PO[5,1] = 1
        PO[6,1] = 1 
    elif iModel == 5:
        # model for sequence generation
        SS = [0,-1,'a','b','c','a','c','d','e','b','c','e','c','d']
        N = len(SS)
        PO = np.zeros((N,N))
        PO[0,2] = 1
        PO[2,3] = 1
        PO[3,4] = 1
        PO[4,5] = 0.2
        PO[4,8] = 0.8
        PO[5,6] = 1
        PO[6,7] = 1
        PO[7,1] = 1
        PO[8,9] = 1
        PO[9,10] = 1
        PO[10,11] = 1
        PO[11,12] = 1
        PO[12,13] = 1
        PO[13,5] = 0.5
        PO[13,1] = 0.5
    PO = normP(PO)
            
        
    print('SS = ',SS)
    printP(PO)

    return SS, PO
    

"""

PB = constructSymPB(osIn, sym, ng)

Constructs the transition probability matrix P centered around sym using sequences in osIn. 
This is the transition probabilities of sequences of length up to ng left of sym to those right of sym. 
Let's call it the bottle neck matrix. It will be used to find out the number of hidden states needed fro sym in POMM. 

Inputs:
    
    osIn    - input sequences, list of lists of numberics ranging from 1 to N. 
    sym     - center symbol
    ng      - sequence length left or right of sym

Returns

    PB      - the bottle neck transition probabilities  

"""
def constructSymP(osIn, sym, ng):   
    
    uniqueSeqsLeft = []
    uniqueSeqsRight = []
    transitionsCounts = {}
    
    for seq in osIn:
        
        seq = [0] + seq + [-1]  # flank start and end symbols. 
        
        #print(seq)
        nn = len(seq)
        
        for ii in range(1,nn-1):
            if seq[ii] == sym:
                lseq = seq[max(0,ii-ng):ii]
                rseq = seq[ii+1:min(nn,ii+1+ng)] 
                
                #print('    l=',lseq, ' r=',rseq)

                if lseq in uniqueSeqsLeft:
                    i = uniqueSeqsLeft.index(lseq)
                else:
                    uniqueSeqsLeft.append(lseq)
                    i = len(uniqueSeqsLeft) - 1

                if rseq in uniqueSeqsRight:
                    j = uniqueSeqsRight.index(rseq)
                else:
                    uniqueSeqsRight.append(rseq)
                    j = len(uniqueSeqsRight) - 1
                                
                if (i,j) in transitionsCounts.keys():                   
                    transitionsCounts[(i,j)] += 1
                else:
                    transitionsCounts[(i,j)] = 1
                    
    #print(uniqueSeqsLeft)
    #print(uniqueSeqsRight)
    #print(transitionsCounts)
    
    PB = np.zeros((len(uniqueSeqsLeft),len(uniqueSeqsRight)))
    MM = np.zeros(len(uniqueSeqsLeft))
    for i in range(len(uniqueSeqsLeft)):
        for j in range(len(uniqueSeqsRight)):
            if (i,j) in transitionsCounts.keys():
                PB[i,j] = transitionsCounts[(i,j)]
                MM[i] += PB[i,j] 
    
    #print('PB:')
    #print(PB)
    PB = np.array(PB,dtype=np.float64)
    # scale
    for i in range(len(uniqueSeqsLeft)):
        PB[i,:] /=MM[i]
        #PB[i,:] /= sqrt(sum(PB[i,:]*PB[i,:]))

    return PB
    

# use unique sequences and counts to construct PB for sym.  
def constructSymPuniqueSeqs(osU, osK, sym, ng): 
    
    uniqueSeqsLeft = []
    uniqueSeqsRight = []
    transitionsCounts = {}
    
    for iu in range(len(osU)):
        seq = list(osU[iu])
        cc = osK[iu]
        seq = [0] + seq + [-1]  # flank start and end symbols. 
                
        nn = len(seq)       
        for ii in range(1,nn-1):
            if seq[ii] == sym:
                lseq = seq[max(0,ii-ng):ii]
                rseq = seq[ii+1:min(nn,ii+1+ng)] 
                
                if lseq in uniqueSeqsLeft:
                    i = uniqueSeqsLeft.index(lseq)
                else:
                    uniqueSeqsLeft.append(lseq)
                    i = len(uniqueSeqsLeft) - 1

                if rseq in uniqueSeqsRight:
                    j = uniqueSeqsRight.index(rseq)
                else:
                    uniqueSeqsRight.append(rseq)
                    j = len(uniqueSeqsRight) - 1
                    
                if (i,j) in transitionsCounts.keys():                   
                    transitionsCounts[(i,j)] += cc
                else:
                    transitionsCounts[(i,j)] = cc
                        
    PB = np.zeros((len(uniqueSeqsLeft),len(uniqueSeqsRight)))
    MM = np.zeros(len(uniqueSeqsLeft))
    for i in range(len(uniqueSeqsLeft)):
        for j in range(len(uniqueSeqsRight)):
            if (i,j) in transitionsCounts.keys():
                PB[i,j] = transitionsCounts[(i,j)]
                MM[i] += PB[i,j] 
    
    PB = np.array(PB,dtype=np.float64)
    # scale
    for i in range(len(uniqueSeqsLeft)):
        PB[i,:] /=MM[i]

    return PB
    
    
    
"""

Compute the state vector using approximate ranks of PBs for each symbol

S = getStateVecUsingRanks(osIn, symsNumeric, cutOff = 0.1)

Inputs:
    
    osIn        - input sequences, should be the numeric sequences. 
    symsNumeric - symbols in the sequences
    ng          - length of context dependence or n-gram degree. 
    cutOff      - cut off the sigular values for getting the approximate ranks. 
    
Returns:

    S       - state vectors. 

""" 

def getStateVecUsingRanks(osIn, symsNumeric, ng, cutOff = 0.1):
    
    print('Getting the state vector using rank estimates. ng=',ng,' cutOff=',cutOff)

    # get PB. 
    S = [0, -1]
    for sym in symsNumeric:
        print(' Constructing PB for sym=',sym)      
        PB = constructSymP(osIn, sym, ng-1)
            
        nS = 1
        
        if min(PB.shape) > 1:
                        
            cm = min(ng,min(PB.shape))          
            svd = TruncatedSVD(n_components=cm)

            # Fit the model to the data
            svd.fit(PB)

            # Access the singular values
            singular_values = svd.singular_values_
            singular_values /= singular_values[0]
            
            nS = len(np.where(singular_values > cutOff)[0])
        print('     numStates = ',nS)
        for i in range(nS):
            S.append(sym)
    print(' estimated S=',S)
    return S        
                
    
"""

Derive POMM by computing the approximate rank of PB matrix. This replaces the n-gram approach. 

S, P, pv, PbT, Pbetas = PBRankPOMM(osIn, ngramStart = 1, fnSave='') 

Parameters:

    osIn        - input sequences in numbers. 
    ngramStart  - starting value of ngram when constructing PB matrix. Default 1, Markov model. 
    fnSave      - filename of saving intermediate results.
    
Returns:

    S           - state vector
    P           - transition matrix
    pv          - p value
    PbT         - Pbeta of osIn given the model
    Pbetas      - Pbetas of the samples. 

"""

def PBRankPOMM(osIn, ngramStart = 1, fnSave=''):

    print('Constructing POMM with the approximate rank method...')
    
    osU,osK,symU = getUniqueSequences(osIn)
    print(' Num unique sequences = ',len(osU))
    print(' Syms ',symU)
    
    maxNG = 100
    cutOffs = [0.1,0.2,0.3,0.4,0.5]
    ng = ngramStart
    while ng < maxNG:
        print('\n   Testing nGram size ng = ',ng)
        
        print(' Computing number of states for syms using the approximate rank method...')
        t1 = time.time()
        ranksRets = [[None] * len(symU) for ic in range(len(cutOffs))]
        # List to hold the thread objects
        threads = []
        # Creating and starting threads
        for sym in symU:
            thread = threading.Thread(target=getApproxPBRank, args=(ranksRets,osU,osK,sym,ng,cutOffs))
            threads.append(thread)
            thread.start()
        # Wait for all threads to complete
        for thread in threads:
            thread.join()           
        t2 = time.time()
        print('     Used ',t2-t1,'sec')
        
        # try different cutoffs 
        flag = 0    
        S0 = []
        for ic in range(len(cutOffs)):
            print('     Testing states with cutOff=',cutOffs[ic])
            
            S = [0, -1]
            for sym in symU:
                nS = ranksRets[ic][sym-1]
                for ii in range(nS):
                    S.append(sym)
            print(' S=',S)
            N = len(S)
            
            if S == S0:
                print(' Already tested. Skip this cut off.\n')
                continue
            if flag == 1 and len(S) > len(S0):
                print(' More complex model then before. Skip this cut off.\n')
                continue    

            # get the transition matrix. 
            print(' BW algorithm for the transition matrix...') 
            t1 = time.time()
            pTol = 1e-3 # tolerance of the transition probabilties. 
            maxSteps = 10000    
            
            if 0:   # use multiple processors for BW selecting the best llk model
            
                Ps = []
                for irun in range(nProc):
                    P = normP(rand(N,N))
                    Ps.append([osU,osK,S,P,pTol,maxSteps])
                # LEGACY multiprocessing path: Baum-Welch inside PBRankPOMM, an
                # alternative top-level entry (default is testNGramPOMMSearch).
                # BW is deprecated; left on Pool intentionally.
                pool = Pool(processes = nProc)
                res = pool.map(BWPOMMCFun,Ps,chunksize = 1)
                pool.close()
                pool.join()     
                ML = [ml for (ml, P, iterations) in res]
                ML = np.array(ML)
                iid = ML.argmax()
                P = res[iid][1]
            
            else:   # call multi-thread C function model.
            
                P = normP(rand(N,N))
                ml,P = BWPOMMCFun(osU, osK, S, P, pTol, maxSteps, nProc)         
                
            t2 = time.time()
            print('     Used ',t2-t1,'sec')
            
            # test the statsicial signifance. 
            t1 = time.time()
            pv, Pbetas, PbT = getPVSampledSeqsPOMM(S, P, osIn)
            print(f' Pb sampled range=({Pbetas.min():.3f}, {Pbetas.max():.3f}) seq Pb= {PbT:.3f}')
            t2 = time.time()
            print('     Used ',t2-t1,'sec')

            if fnSave != '':
                savePBRankPOMMRes(S,P,ng,pv,PbT,fnSave)
                
            print(' S=',S)
            if pv > pValue:
                print(f' Accepted pv= {pv:.3f}')
                flag = 1
                S0 = S
                P0 = P
            elif flag == 1:         
                print(f' Rejected pv= {pv:.3f}')
                print(' Reverting back to previously accepted model.')
                flag = 2
                S = S0.copy()
                P = P0.copy()
                break
            else:   
                print(f' Rejected pv= {pv:.3f}')
                break
        if flag != 0:
            break       
        else:
            ng += 1  # test next n gram.    

    print('Final S=',S)             
    return S, P, pv, PbT, Pbetas 
    
    
def getApproxPBRank(ranksRets,osU,osK,sym,ng,cutOffs):
    
    PB = constructSymPuniqueSeqs(osU, osK, sym, ng-1)
    
    for ic in range(len(cutOffs)):
        cutOff = cutOffs[ic]
        nS = 1      
        if min(PB.shape) > 1:
            cm = min(PB.shape)      
            if 1: # use the sparse matrix randomized svd approach   

                # make it a parse matrix. 
                PB = csr_matrix(PB)
                # Perform randomized SVD
                U, Sigma, VT = randomized_svd(PB, n_components=cm, n_iter=5, random_state=None)
                thr = Sigma[0] * cutOff
                nS = sum(Sigma > thr)
        
            if 0:                   
                svd = TruncatedSVD(n_components=cm)
                # Fit the model to the data
                svd.fit(PB)
                # Access the singular values
                singular_values = svd.singular_values_
                singular_values /= singular_values[0]               
                nS = len(np.where(singular_values > cutOff)[0])

        ranksRets[ic][sym-1] = nS
    
def savePBRankPOMMRes(S,P,ng,pv,PbT,fnSave):
    print(' Saving the results to ',fnSave)
    fn = open(fnSave,'wb')
    pickle.dump([S,P,ng,pv,PbT],fn)
    fn.close()  

def loadPBRankPOMMRes(fnSave):
    print('Reading previous run from ',fnSave)
    fn = open(fnSave,'rb')
    S,P,ng,pv,PbT = pickle.load(fn)
    fn.close()
    return S,P,ng,pv,PbT        
    
def testPBRankPOMM():
    
    S, P = getTestModel(iModel = 5)
    
    nSeq = 200
    seqsOrig = generateSequencePOMM(S,P,nSeq)
    sylLabels = list(np.unique(S[2:]))
                        
    osIn, repeatNumSeqs, symsNumeric, _ = getNumericalSequencesNonRepeat(seqsOrig,sylLabels) 

    PBRankPOMM(osIn, ngramStart = 1, fnSave='testPBRankPOMM.dat')   
    
"""
    
S, P, pv, PBs, PbT = PBnGramSearch(osIn, ngramStart = 1,  fnSave='')

    Construct ngram model, then merge states by comparing the downstream symbol sequences of length up to n. 
    
    Parameters:
        osIn        - sequences in numeric form
        ngramStart  - starting point of n gram for search.
        fnSave      - save the ngrams during the search. 
        
    Returns:
        S           - state vector
        P           - transition probabilities
        PBs         - sampled Pbs
        PbT         - Pb of the observed sequence. 

""" 

def PBnGramSearch(osIn, ngramStart = 1, fnSave=''):
        
    print('Constructing POMM with nGram transition diagram and state merging based on downstream sequences...')
    flag = 0
    maxNG = 200
    
    for ng in range(ngramStart,maxNG):
        print('\nTesting nGram size ng = ',ng)
        
        # construct nGram POMM
        S, P, SnumVis = constructNGramPOMMC(osIn, ng)
        #S, P, SnumVis = constructNGramPOMM(osIn, ng)
        
        # test the statsicial signifance. 
        pv, PBs, PbT = getPVSampledSeqsPOMM(S, P, osIn)
        print(f' Pb sampled range=({PBs.min():.3f}, {PBs.max():.3f}) seq Pb= {PbT:.3f}')

        if fnSave != '':
            saveNGramPOMMSearchRes(S,P,ng,pv,PbT,SnumVis,fnSave)
            
        print(' S=',S)
        if pv > pValue:
            print(f' Accepted pv= {pv:.3f}')
            flag = 1
            break
        else:
            print(f' Rejected pv= {pv:.3f}')
                    
    if flag == 0:
        print('WARNING: in NGramPOMMSearch: no NGram model accepted up until ng=',ng)
        return S, P, pv, PBs, PbT
    
    
    # test merge states.
    syms = list(np.unique(S[2:]))
    
    for sm in syms:
        iid = np.where(sm == np.array(S))[0]
        if len(iid) <= 1:
            continue
        print(' Test merging states for sym  = ',sm)

        # construct the PB matrix for the symbol. 

        t1 = time.time()
        results = {}
        threads = []
        # Creating and starting threads
        for i in range(len(iid)):
            iState = iid[i]
            thread = threading.Thread(target=computePBFromSym, args=(S,P,ng,iState,results,i))
            threads.append(thread)
            thread.start()
        # Wait for all threads to complete
        for thread in threads:
            thread.join()
        
        nGramInds = {}
        for i in range(len(iid)):
            seqs, probs = results[i]
            for ss in seqs:
                ss = tuple(ss)
                if ss not in nGramInds.keys():
                    nGramInds[ss] = len(nGramInds.keys())
                    
        M = len(nGramInds.keys())
        PB = np.zeros((len(iid),M))
        for i in range(len(iid)):
            seqs, probs = results[i]
            for kk in range(len(seqs)):
                ss = tuple(seqs[kk])
                pp = probs[kk]
                jj = nGramInds[ss]
                PB[i,jj] = pp
            PB[i,:] /= np.sum(PB[i,:]) 
        
        for i in range(len(iid)):
            PB[i,:] /= np.sqrt(np.sum(PB[i,:] * PB[i,:]))
        
        t2 = time.time()
        print('     Getting PB used ',t2-t1,' sec')
        
        t1 = time.time()
        merged0 = []
        for ccMerge in [0.2, 0.1, 0.05]:
            
            print('     Testing ccMerge=',ccMerge) 
            
            N = len(S)
            print(' S=',S)
            PTest = P.copy()
            SnumVisTest = SnumVis.copy()

            iidsToDelete = []
            merged = []
            for i in range(len(iid)):
                ii = iid[i]
                if ii in iidsToDelete:
                    continue

                for j in range(i+1,len(iid)):
                    jj = iid[j]
                    if jj in iidsToDelete:
                        continue
                    # check if this should be merged. 
                    cc = 1 - np.sum(PB[i,:] * PB[j,:])
                                    
                    if cc < ccMerge:
                        print('     merging states (',ii,jj,') sym=',sm)
                        for kk in range(N):
                            if kk == ii or kk == jj:
                                continue
                            if SnumVisTest[ii]+SnumVisTest[jj] == 0:
                                PTest[ii,kk] = 0
                                PTest[jj,kk] = 0
                                continue
                            PTest[ii,kk] = SnumVisTest[ii]*1.0/(SnumVisTest[ii]+SnumVisTest[jj]) * PTest[ii,kk] + \
                                           SnumVisTest[jj]*1.0/(SnumVisTest[ii]+SnumVisTest[jj]) * PTest[jj,kk]                                    
                            PTest[jj,kk] = 0
                            SnumVisTest[ii] = SnumVisTest[ii]+SnumVisTest[jj]
                            SnumVisTest[jj] = 0
                        PTest[jj,1] = 1.0
                        for kk in range(N):
                            if kk == ii or kk == jj:
                                continue
                            PTest[kk,ii] = PTest[kk,ii] + PTest[kk,jj]
                            PTest[kk,jj] = 0
                        PTest[ii,jj] = 0                                    
                        iidsToDelete.append(jj)
                        merged.append([ii,jj])
                                                
            # delete states
            if len(iidsToDelete) > 0:   
            
                if merged == merged0:
                    print('         This merge already tested. Skip. ')
                    continue
                merged0 = merged

                # test if the merge is good. 
                PTest = normP(PTest)
                pvTest, PBsTest, PbTTest = getPVSampledSeqsPOMM(S, PTest, osIn)
                print(f'     Pb sampled range=({PBsTest.min():.3f}, {PBsTest.max():.3f}) seq Pb= {PbTTest:.3f}')

                if pvTest > pValue:
                    print(f'     merge accepted pv= {pv:.3f}')
                    SnumVis = SnumVisTest.copy()
                    iidsToDelete = list(np.sort(iidsToDelete))
                    P = PTest.copy()
                    for jj in iidsToDelete[::-1]:
                        S = S[:jj] + S[jj+1:]
                        P = np.delete(P,jj,axis=0)
                        P = np.delete(P,jj,axis=1)
                        SnumVis = SnumVis[:jj] + SnumVis[jj+1:]
                    pv = pvTest
                    PBs = PBsTest
                    PbT = PbTTest   
                    break
                else:
                    print('     merge rejected.')
                    iidsToDelete0 = iidsToDelete
                
                if fnSave != '':
                    saveNGramPOMMSearchRes(S,P,ng,pv,PbT,SnumVis,fnSave)
            else:
                print('     No merger candidate.')
                break
        t2 = time.time()
        print('     Testing mergers used ',t2-t1,' sec\n')
        
    # final model. 
    print('Found model S=',S)
    print('pv=',pv) 
    print('Pb=',PbT)
    
    return S, P, pv, PBs, PbT
    
def computePBFromSym(S,P,ng,iState,results,i):
    
    frontStates = [iState]  # frontier of growth. 
    frontSeqs = [[S[iState]]]   # sequences correspoding to the front states
    frontLogProbs = [0.0]       # log probabilities. 
    
    nGramSeqs = []
    nGramProbs = []
    
    N = len(S)
    
    for istep in range(ng):
        
        fStates = []
        fSeqs = []
        fLogProbs = []

        for kk in range(len(frontStates)):
            
            ids = frontStates[kk]
            seq = frontSeqs[kk]
            logProb = frontLogProbs[kk]
            
            for jj in range(N):
                p = P[ids,jj]
                if p > pTolence: 
                    logP = logProb + np.log(p)
                    seq2 = seq + [S[jj]]
                    
                    if jj == 1: # this is the end state. 
                        nGramSeqs.append(seq2)
                        nGramProbs.append(np.exp(logP))
                        
                    else:
                        fStates.append(jj)
                        fSeqs.append(seq2)
                        fLogProbs.append(logP)


        
        frontStates = fStates
        frontSeqs = fSeqs
        frontLogProbs = fLogProbs

        if len(frontStates) == 0:
            break       
            
    for kk in range(len(frontStates)):
        seq = frontSeqs[kk]
        logProb = frontLogProbs[kk]
        nGramSeqs.append(seq)
        nGramProbs.append(np.exp(logProb))

    results[i] = [nGramSeqs,nGramProbs]     
    
    

def testPBnGramSearch():
    
    S, P = getTestModel(iModel = 5)
    
    nSeq = 100
    seqsOrig = generateSequencePOMM(S,P,nSeq)
    sylLabels = list(np.unique(S[2:]))
                        
    osIn, repeatNumSeqs, symsNumeri, _ = getNumericalSequencesNonRepeat(seqsOrig,sylLabels) 
    
    S, P, pv, PBs, PbT = PBnGramSearch(osIn, ngramStart = 1, fnSave='testPBnGramSearch.dat')
        
def testGetNumericalSequencesNonRepeatCreateSyllableLabels():
    
    seqs = ['AAABCC', 'AABBC','ABC']
    
    numericSeqs, syllableLabels, Syms, Syms2 = getNumericalSequencesNonRepeatCreateSyllableLabels(seqs)
    print(Syms)
    print(Syms2)
    print(syllableLabels)
    for seq, nseq in zip(seqs,numericSeqs):
        print(seq, nseq)
        
def testNGramPOMMSearch(
    samplingBackend="auto", samplingDevice=None, samplingSeed=None,
    nSample=10000, saveResults=True, makePlot=True,
    openPlot=True, sequenceBackend="auto", sequenceDevice=None,
    bwBackend="auto", bwDevice=None, bwSeed=None, bwMaxSteps=10000,
    bwPTol=1e-6, bwIterationsPerDispatch=50, bwMemoryBudgetBytes=None
):
    
    #filename = '0mA_annot_observed_sequences.txt'
    #filename = 'baseline_subset_2.txt'
    filename = 'baseline_subset_1.txt'		

    filenameSave = f'{filename}.POMM.dat'

    print(f'\nLoading sequeces from {filename}')
    with open(filename,'r') as f:
        dat = f.read()
    dat = dat.strip()
    
    seqs = dat.split('\n')    
    syllableLabels = list(sorted(set("".join(seqs))))
    print(f'syllableLabels: {syllableLabels} numSeqs: {len(seqs)}\n') 
    
    osIn, repeatNumSeqs, Syms, Syms2 = getNumericalSequencesNonRepeat(seqs, syllableLabels)

    print('Inferring POMM using the N-gram method ...')
    stateMergeParam=[1.0,0.1,0.1]
    Pcut = 0.001
    S, P, pv, PBs, PbT = NGramPOMMSearch(
        osIn, pValue=pValue, stateMergeParam=stateMergeParam, Pcut=Pcut,
        nSample=nSample, fnSave=filenameSave if saveResults else None,
        samplingBackend=samplingBackend, samplingDevice=samplingDevice,
        samplingSeed=samplingSeed, sequenceBackend=sequenceBackend,
        sequenceDevice=sequenceDevice, bwBackend=bwBackend,
        bwDevice=bwDevice, bwSeed=bwSeed, bwMaxSteps=bwMaxSteps,
        bwPTol=bwPTol, bwIterationsPerDispatch=bwIterationsPerDispatch,
        bwMemoryBudgetBytes=bwMemoryBudgetBytes
    )

    if saveResults:
        print(f"Saving the POMM to {filenameSave}")
        with open(filenameSave, "wb") as f:
            pickle.dump([S, P, pv, PBs, PbT, osIn, Syms, Syms2], f)

    if makePlot:
        fnFig = f'{filenameSave}.pdf'
        print(f'Saving transition diagram to {fnFig}')
        S2 = [0,-1]
        for ss in S[2:]:
            S2.append(Syms2[ss])
        plotTransitionDiagram(
            S2, P, Pcut=0.001, filenamePDF=fnFig,
            removeUnreachable=False, markedStates=[], labelStates=0
        )
        if openPlot and is_mac:
            os.system(f'open {fnFig}')

    return S, P, pv, PBs, PbT
    
                    
if __name__ == "__main__":
    
    
    #testPBRankPOMM()
    
    #testPBnGramSearch()
    
    #testGetNumericalSequencesNonRepeatCreateSyllableLabels()
    
    # Backends are selected automatically. Explicit arguments can still be
    # supplied to force a backend for benchmarking or debugging.
    testNGramPOMMSearch()
