/*
These are C-functions used in POMM.py
 
Copyright (C) 2016, Dezhe Z. Jin (dzj2@psu.edu)

	This program is free software: you can redistribute it and/or modify
	it under the terms of the GNU General Public License as published by
	the Free Software Foundation, either version 3 of the License, or
	(at your option) any later version.

	This program is distributed in the hope that it will be useful,
	but WITHOUT ANY WARRANTY; without even the implied warranty of
	MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
	GNU General Public License for more details.

	You should have received a copy of the GNU General Public License
	along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#ifndef LIBPOMM_H_INCLUDED
#define LIBPOMM_H_INCLUDED

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <float.h>
#include <stdint.h>
#include <time.h>

/*
This the Baum-Welch algorithm for learning POMM. 
The sequences are assumed to have the state and end states. 
Returns the transition matrix P after using the observed sequence osIn.
Note that osIn is the list of unique sequences observed. osK is number of times the sequences are observed. 
Use GetUniqueSequences before calling this function. 
Parameters. 
	nSeq - length of concatenated sequence osIn
	osIn - concatenated sequence. use 0 and -1 signal start and end of a sequence. 
	nU - number of unique sequences.
	osK - number of occurance of each sequence 
	N - total number of states, includeing the start and the end states. 
	stateSym - array of length  N, symbols of each state. The first two are 0, -1 for the start and the end states/ 
	P - array of length N^2, transition matrix
	ml - maximum likelihood
	pTol - maximum changes in P for stopping iteration.
	maxIter - maximum iterations. 
	randSeed - seed for random number generator. If -1, assumes that P is setup already. 
	nUnreachable - output count of unreachable unique sequences.
	nIterations - output number of EM iterations performed.
Returns log-likelihood of the sequences
*/

double BWPOMMC(int nSeq, int *osIn, int nU, int *osK, int N, int *stateSyms,
               double *P, double pTol, int maxIter, int randSeed,
               int *nUnreachable, int *nIterations);

/* Same EM as BWPOMMC, visiting only the existing connections. Used for the
   refits after merging, where P is sparse. No random numbers are used. */
double BWPOMMCSparse(int nSeq, const int *osIn, int nU, const int *osK, int N,
                     const int *stateSyms, double *P, double pTol, int maxIter,
                     int *nUnreachable, int *nIterations);
int POMMPrepareMergedPair(int N, const int *rowPtr, const int *colInd,
                          const double *val, int ii, int jj, double ai, double aj,
                          int *from, int *to, double *p, unsigned char *reachable,
                          int *nFitted);
int BWPOMMCMergedPair(int nSeq, const int *osIn, int nU, const int *osK, int N,
                      const int *stateSyms, const int *rowPtr, const int *colInd,
                      const double *val, int ii, int jj, double ai, double aj,
                      double pTol, int maxIter, int *from, int *to, double *p,
                      unsigned char *reachable, int *nFitted, double *ml,
                      int *nUnreachable, int *nIterations);

int BWPOMMCPlannedGroup(int nSeq, const int *osIn, int nU, const int *osK, int N,
                        const int *stateSyms, const int *rowPtr, const int *colInd,
                        const double *val, double pTol, int maxIter,
                        int *from, int *to, double *p, unsigned char *reachable,
                        int *nFitted, double *ml, int *nUnreachable, int *nIterations,
                        int *planned);

/*
Data structure for using multi-thread for BW algorithm. 
*/
typedef struct BWData BWData;
struct BWData {
	int N;			//number of states. 
	int T;			//length of sequence. 
	int	*osK;		//copy number of unique sequences
	int iUStart;	//start of the copy number
	int *osIn;		//input sequence.
	int kkStart;	//start index in osIn to work in this thread
	int kkEnd;		//end index in osIn to work in this thread
	int *stateSyms;	//size N
	int *os;		//size T
	double *P;		//size N x N
	double *PO;		//size N x N, transitions counts to be added to the total
	double *logA; 	//size N x T, log alphas
	double *logB;	//size N x T, log betas
	double *x;		//size max(N, T), work space. 
	double llk;	//number, maximum likelihood to be added to the total
};

void PrintTransitionMatrix(int N, double * P);

/*
Get unique sequences in sequence osIn.
Parameters:
	nSeq - length of sequences. 
	osIn - sequences. sequences start with 0, end with -1. 
	nSeqU - length of osU. 
	osU - unique sequencecs. sequences start with 0, end with -1. 
	nUniique - number of unique sequences.
	osK - array, number of time each sequence occured. 
*/
void GetUniqueSequences(int nSeq, int *osIn, int *nSeqU, int *osU, int *nUnique, int *osK);

//normalize the transition matrix. The first row is the start state, the second row is the end state. 
void norm(int N, double *P);

//tree of state notes. 

typedef struct Node Node;
struct Node {
	Node *parent; //pointer to the parent. 
	int ii;	  		//state id. 
	double P;	  	//probability of the state sequence to this point. 
};


typedef struct LinkedList LinkedList;
struct LinkedList {
	LinkedList *next; 	//pointer to the next in the list. 
	Node *node;			//pointer to the node at the end of the tree structure. 
};

//single linked list of nodes
LinkedList* GetLastInList(LinkedList *list);
void AppendNodeToList(LinkedList **list, Node *node);
void AddNodeToHead(LinkedList **list, Node *node);
void DeleteList(LinkedList **list);

typedef struct DLinkedList DLinkedList;
struct DLinkedList {
	DLinkedList *next; 	//pointer to the next in the list. 
	DLinkedList *pre; 	//pointer to the next in the list. 
	Node *node;			//pointer to the node at the end of the tree structure. 
};

//double linked list of nodes
void AddNodeToHeadD(DLinkedList **list, Node *node);
void DeleteListD(DLinkedList **list);

//compute the sequennce probability. 
//seq starts with 0 and ends with -1. 
// compute the sequence probability using CSR transition matrix P.
// start state is 0 and end state is 1.
// seq[0] should correspond to start symbol/state condition,
// seq[ns-1] should correspond to end condition.
double computeSeqProbPOMM_CSR(
    int N,
    int *S,
    int *row_ptr,
    int *col_ind,
    double *Pval,
    int ns,
    int *seq
);

typedef struct {
    int N;
    int nnz;
    int *rowPtr;
    int *colInd;
    double *val;
} CSRMatrix;

void FindUniqueStateSequencesC_CSR(
    CSRMatrix *A,
    LinkedList **ends,
    LinkedList **allNodes,
    double PSsmall
);

void FindUniqueSequencesC_CSR(
    int N,
    int *S,
    CSRMatrix *A,
    int *Ns,
    double **Ps,
    LinkedList ***Seqs,
    double PSsmall
);


//find all unique sequences and probabilities up to a tolerance. 
//returns number of unique sequences. 
//pointer seqP will be pointing to the transition probabilities of the unique sequences
//seqP[0] is the sequence length. 
double *getUniqueSeqProbsPOMM_CSR(int N, int *S, CSRMatrix *A);

//find modified sequence completeness distribution. the size of set is nSeqs, P is in the compressed CSR format.
void getModifiedSequenceCompletenessSamplingModelCSR_C(
    int nSeqs,
    int N,
    int *S,
    int nnz,
    int *rowPtr,    // CSR row pointer, length N + 1
    int *colInd,    // CSR column indices, length nnz
    double *val,    // CSR nonzero values, length nnz
    int nSample,
    double *PBs,
    double beta,
    int randSeed
);

//Reentrant, enumeration-free variant of the modified-sequence-completeness
//sampler.  The caller enumerates the unique-sequence probabilities pU once
//(as returned in getUniqueSeqProbsPOMM_CSR's seqP[1..nU]) and passes them in,
//so enumeration is NOT repeated per worker.  Uses a per-call RNG state (no
//global rand/srand), so callers may run many of these concurrently on threads.
void sampleModifiedCompletenessFromProbs_C(
    double *pU,         // unique-sequence probabilities, length nU
    int nU,             // number of unique sequences
    int nSeqs,          // sequences drawn per Monte-Carlo sample
    int nSample,        // number of samples to draw
    double beta,        // total-variation weight
    unsigned int seed,  // RNG seed for this call
    double *PBs         // output distribution, length nSample
);

//Build the alias table ONCE into two parallel arrays (alias index + prob) so
//it can be shared read-only across sampling threads (see sampleFromAliasArrays_C).
void buildAliasTableArrays_C(double *pU, int nU, int *aliasOut, double *probOut);

//Sample the modified-sequence-completeness null from a prebuilt alias table
//(parallel arrays), shared read-only across threads.  Reentrant (per-call RNG
//state); only the small counts buffer is thread-local.
void sampleFromAliasArrays_C(
    const int *alias,   // prebuilt alias indices, length nU
    const double *prob, // prebuilt alias probabilities, length nU
    double *pU,         // unique-sequence probabilities, length nU
    int nU,             // number of unique sequences
    int nSeqs,          // sequences drawn per Monte-Carlo sample
    int nSample,        // number of samples to draw
    double beta,        // total-variation weight
    unsigned int seed,  // RNG seed for this call
    double *PBs         // output distribution, length nSample
);


//free memory pointed by pt double, called from Python using CDLL. 
void freeArray(double *pt);
//free memory pointed by pt int, called from Python using CDLL.
void freeArrayInt(int *pt);

typedef struct {
    int N;
    int* S;
    double* P;
    int* StateNumVis;
} ThreeArrays;

/*
	Construct a POMM equivalent to n-gram. ng=1 is the Markov model.
	Note that pointers S and P must be freed after returning Python. Use freeArray.

	Innputs

	nSeq 	- number sequences
	osIn	- sequences, expecting numerical sequences.
	ng		- order of the Markov model. 
	S		- state vector
	P		- probability
	 
	Returns 

	Structure ThreeArrays containing S, P, StateNumVis, N.
 
*/ 
ThreeArrays* constructNGramPOMMC(int nSeq, int *osIn, int ng);
void freeThreeArrays(ThreeArrays *pt);

/* Exact Monte Carlo null for P_b (see pomm_exact_core.h). */
int pommExactPrepare(int N, const int *S, const int *rowPtr,
    const int *colInd, const double *val, int *outCol, int *outSym,
    double *outVal, uint32_t *outAlias, uint32_t *outThresh);

int pommExactNullPb(int N, const int *sym, const int *rowPtr, const int *col,
    const int *colSym, const double *val, const uint32_t *alias,
    const uint32_t *thresh, int capacity, int nSeq, double beta,
    uint64_t seed, uint64_t stream, uint64_t replicateStart, int nReplicates,
    int maxLen, double *outPb, long long *events);

double pommExactObservedPb(int N, const int *sym, const int *rowPtr,
    const int *col, const int *colSym, const double *val, int capacity,
    int U, const int *tokens, const int *offsets, const double *counts,
    double beta, double *outProbs, int *status);


int pommExactNullPbSingle(int N, const int *sym, const int *rowPtr, const int *col,
    const int *colSym, const float *val, const uint32_t *alias,
    const uint32_t *thresh, int capacity, int nSeq, double beta,
    uint64_t seed, uint64_t stream, uint64_t replicateStart, int nReplicates,
    int maxLen, double *outPb, long long *events);

double pommExactObservedPbSingle(int N, const int *sym, const int *rowPtr,
    const int *col, const int *colSym, const float *val, int capacity,
    int U, const int *tokens, const int *offsets, const int *counts,
    double beta, int *status);

#endif
